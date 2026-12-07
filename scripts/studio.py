"""Mesh reprojection of archived G1 qpos. No integrator, controller or inference."""

import cv2
import mujoco as mj
import numpy as np

W, H = 576, 480
PARENTS = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 9, 14, 15, 16)


def color(value, alpha=1.0):
    return np.array([int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [alpha], np.float32)


RAW, FULL, HUMAN = color("D46A34"), color("1B7A6E"), color("6D5B8E")
EYE = np.eye(3).ravel()
ZERO = np.zeros(3)


class Studio:
    def __init__(self, xml, order):
        spec = mj.MjSpec.from_file(str(xml))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.visual.global_.fovy = 37
        spec.visual.quality.shadowsize = 1024
        spec.visual.headlight.ambient = [0.55] * 3
        spec.visual.headlight.diffuse = [0.38] * 3
        spec.visual.headlight.specular = [0.10] * 3
        spec.visual.rgba.fog = [0.96, 0.975, 0.985, 1]
        spec.visual.map.fogstart, spec.visual.map.fogend = 3, 9
        spec.add_texture(
            name="studio-sky",
            type=mj.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.97, 0.98, 0.99],
            rgb2=[0.92, 0.95, 0.97],
            width=256,
            height=256,
        )
        spec.add_texture(
            name="grid",
            type=mj.mjtTexture.mjTEXTURE_2D,
            builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=[0.96, 0.97, 0.98],
            rgb2=[0.96, 0.97, 0.98],
            mark=mj.mjtMark.mjMARK_EDGE,
            markrgb=[0.75, 0.79, 0.82],
            width=256,
            height=256,
        )
        floor = spec.add_material(
            name="matte",
            texrepeat=[48, 48],
            texuniform=False,
            specular=0,
            reflectance=0,
            rgba=[0.88, 0.91, 0.93, 1],
        )
        floor.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        spec.worldbody.add_geom(
            name="studio-floor",
            type=mj.mjtGeom.mjGEOM_PLANE,
            size=[12, 12, 0.01],
            group=2,
            rgba=[0.88, 0.91, 0.93, 1],
            contype=0,
            conaffinity=0,
        ).material = "matte"
        spec.worldbody.add_light(
            name="key",
            pos=[2, -2, 6],
            dir=[-0.3, 0.25, -1],
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.46] * 3,
            specular=[0.12] * 3,
            castshadow=False,
        )
        self.model = spec.compile()
        names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        if order is not None and names != order:
            raise ValueError("G1 DOF names differ from archive")
        self.visual = self.model.geom_group == 1
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, H, W, max_geom=1800)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[[1, 2]] = 1

        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE

    def pose(self, pose, rgba):
        self.model.geom_rgba[self.visual] = rgba
        self.data.qpos[:] = pose
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_camlight(self.model, self.data)

    def line(self, a, b, width, rgba, kind=mj.mjtGeom.mjGEOM_CAPSULE):
        if np.linalg.norm(b - a) < 1e-6:
            return
        scene = self.renderer.scene
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(g, kind, ZERO, ZERO, EYE, rgba)
        mj.mjv_connector(g, kind, width, a, b)
        g.specular = 0

    def trail(self, xy, rgba, dashed=False):
        # Dash phase follows arc length, independent of walking speed.
        length = 0.0
        for a, b in zip(xy, xy[1:]):
            delta = b - a
            norm = np.linalg.norm(delta)
            if norm < 1e-6:
                continue
            offset = 0.0
            while offset < norm - 1e-7:
                phase = (length + offset + 1e-8) % 0.13
                on = phase < 0.075
                step = (
                    min(norm - offset, (0.075 - phase if on else 0.13 - phase)) if dashed else norm
                )
                if on or not dashed:
                    z = 0.014 if dashed else 0.009
                    self.line(
                        np.r_[a + delta * (offset / norm), z],
                        np.r_[a + delta * ((offset + step) / norm), z],
                        0.013,
                        rgba,
                    )
                offset += step
            length += norm

    def render(
        self,
        pose,
        rgba,
        center,
        azimuth,
        elevation,
        distance,
        *,
        ghost=None,
        human=None,
        tracks=None
    ):
        self.cam.lookat[:] = center
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.pose(pose, rgba)
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.opt)
        if ghost is not None:
            # Composite the solid foreground silhouette over translucent Raw. Depth
            # ordering within each true mesh is preserved even on coincident surfaces.
            solid = self.renderer.render().copy()
            self.renderer.enable_segmentation_rendering()
            seg = self.renderer.render()
            self.renderer.disable_segmentation_rendering()
            mask = np.isin(seg[:, :, 0], np.flatnonzero(self.visual)) & (
                seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM
            )
            self.pose(ghost, color("D46A34", 0.60))
            self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.opt)
            result = self.renderer.render().copy()
            self.renderer.enable_segmentation_rendering()
            seg = self.renderer.render()
            self.renderer.disable_segmentation_rendering()
            raw_mask = np.isin(seg[:, :, 0], np.flatnonzero(self.visual)) & (
                seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM
            )
            edge = raw_mask & ~cv2.erode(
                raw_mask.astype(np.uint8), np.ones((3, 3), np.uint8)
            ).astype(bool)
            result[mask] = solid[mask]
            result[edge] = (result[edge] * 0.34 + RAW[:3] * 255 * 0.66).astype(np.uint8)
            return result
        if human is not None:
            for k, parent in enumerate(PARENTS):
                if parent >= 0:
                    self.line(human[parent], human[k], 0.026, color("6D5B8E", 0.56))
        if tracks is not None:
            self.trail(tracks[0], rgba)
            self.trail(tracks[1], HUMAN, True)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        return self.renderer.render()

    def close(self):
        self.renderer.close()

"""OpenGL sphere renderer with UV-mapped fluid texture."""
from __future__ import annotations

import math
import numpy as np
import moderngl
import cv2


def _build_sphere_mesh(stacks: int = 64, slices: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate vertex positions, normals, UVs and index buffer for a UV sphere."""
    verts = []
    indices = []

    for i in range(stacks + 1):
        phi = math.pi * i / stacks          # 0 → π  (top → bottom)
        for j in range(slices + 1):
            theta = 2 * math.pi * j / slices  # 0 → 2π

            x = math.sin(phi) * math.cos(theta)
            y = math.cos(phi)
            z = math.sin(phi) * math.sin(theta)

            u = j / slices
            v = i / stacks

            verts.extend([x, y, z,   x, y, z,   u, v])  # pos, normal, uv

    for i in range(stacks):
        for j in range(slices):
            a = i * (slices + 1) + j
            b = a + slices + 1
            indices.extend([a, b, a + 1, b, b + 1, a + 1])

    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


_VERT_SRC = """
#version 330

in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_normal;
out vec2 v_uv;
out vec3 v_world_pos;

void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

_FRAG_SRC = """
#version 330

uniform sampler2D u_fluid_tex;
uniform sampler2D u_base_tex;
uniform vec3 u_light_dir;
uniform float u_fluid_alpha;
uniform float u_time;

in vec3 v_normal;
in vec2 v_uv;
in vec3 v_world_pos;

out vec4 f_color;

void main() {
    vec3 norm = normalize(v_normal);
    vec3 light = normalize(u_light_dir);

    float diff = max(dot(norm, light), 0.0);
    float ambient = 0.18;
    float rim = pow(1.0 - max(dot(norm, vec3(0.0, 0.0, 1.0)), 0.0), 3.0) * 0.4;

    vec4 fluid = texture(u_fluid_tex, v_uv);
    vec4 base  = texture(u_base_tex,  v_uv);

    vec3 sphere_col = mix(vec3(0.04, 0.07, 0.16), vec3(0.1, 0.18, 0.38), v_uv.y);
    sphere_col = sphere_col * (ambient + diff) + vec3(0.3, 0.5, 1.0) * rim;

    vec3 fluid_col = fluid.rgb * vec3(1.8, 0.6, 0.2);
    float fluid_strength = fluid.a * u_fluid_alpha;

    vec3 final_col = mix(sphere_col, fluid_col, fluid_strength);

    float specular = pow(max(dot(reflect(-light, norm), vec3(0.0, 0.0, 1.0)), 0.0), 48.0) * 0.6;
    final_col += vec3(specular);

    f_color = vec4(final_col, 1.0);
}
"""


class SphereRenderer:
    """Renders a UV sphere with a live fluid texture mapped onto it."""

    def __init__(self, width: int, height: int, stacks: int = 64, slices: int = 64) -> None:
        self.width = width
        self.height = height

        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        verts, indices = _build_sphere_mesh(stacks, slices)
        self._vbo = self.ctx.buffer(verts.tobytes())
        self._ibo = self.ctx.buffer(indices.tobytes())
        self._index_count = len(indices)

        self.prog = self.ctx.program(vertex_shader=_VERT_SRC, fragment_shader=_FRAG_SRC)

        stride = 8 * 4  # 8 floats * 4 bytes
        self._vao = self.ctx.vertex_array(
            self.prog,
            [(self._vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")],
            self._ibo,
        )

        tex_size = 256
        self._fluid_texture = self.ctx.texture((tex_size, tex_size), 4)
        self._fluid_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._fluid_texture.use(location=0)

        checker = self._make_checker_texture(tex_size)
        self._base_texture = self.ctx.texture((tex_size, tex_size), 3, checker.tobytes())
        self._base_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._base_texture.use(location=1)

        if "u_fluid_tex" in self.prog:
            self.prog["u_fluid_tex"].value = 0
        if "u_base_tex" in self.prog:
            self.prog["u_base_tex"].value = 1
        if "u_light_dir" in self.prog:
            self.prog["u_light_dir"].value = (0.6, 0.8, 0.5)
        if "u_fluid_alpha" in self.prog:
            self.prog["u_fluid_alpha"].value = 1.0
        if "u_time" in self.prog:
            self.prog["u_time"].value = 0.0

        self._fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture((width, height), 4)],
            depth_attachment=self.ctx.depth_renderbuffer((width, height)),
        )

    def _make_checker_texture(self, size: int) -> np.ndarray:
        img = np.zeros((size, size, 3), dtype=np.uint8)
        block = size // 16
        for i in range(size):
            for j in range(size):
                if ((i // block) + (j // block)) % 2 == 0:
                    img[i, j] = [10, 20, 40]
                else:
                    img[i, j] = [6, 12, 28]
        return img

    def update_fluid_texture(self, fluid_rgba: np.ndarray) -> None:
        """Upload a new RGBA fluid frame to the GPU texture."""
        data = np.ascontiguousarray(fluid_rgba)
        self._fluid_texture.write(data.tobytes())

    def render(self, mvp: np.ndarray, model: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Render the sphere and return a BGR OpenCV frame."""
        self._fbo.use()
        self.ctx.clear(0.02, 0.02, 0.05, 1.0)

        self._fluid_texture.use(location=0)
        self._base_texture.use(location=1)

        if "u_mvp" in self.prog:
            self.prog["u_mvp"].write(mvp.astype(np.float32).tobytes())
        if "u_model" in self.prog:
            self.prog["u_model"].write(model.astype(np.float32).tobytes())
        if "u_time" in self.prog:
            self.prog["u_time"].value = time

        self._vao.render()

        raw = self._fbo.color_attachments[0].read()
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        img = cv2.flip(img, 0)
        return img

    def release(self) -> None:
        self._vao.release()
        self._vbo.release()
        self._ibo.release()
        self._fluid_texture.release()
        self._base_texture.release()
        self._fbo.release()
        self.prog.release()
        self.ctx.release()

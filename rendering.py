"""OpenGL compatibility renderer, using the same perspective as pointer picking."""
from itertools import combinations, product
from math import radians, tan

import numpy as np
import pygame
from OpenGL import GL as gl

from cube import FACE_FRAMES, NORMALS, Cube
from interaction import Hit, View

COLORS = {
    "U": (0.94, 0.96, 1.0), "D": (1.0, 0.79, 0.08),
    "R": (0.96, 0.13, 0.22), "L": (1.0, 0.39, 0.08),
    "F": (0.10, 0.83, 0.42), "B": (0.13, 0.39, 1.0),
}


def polygon(vertices, normal) -> None:
    gl.glNormal3fv(normal)
    for vertex in vertices:
        gl.glVertex3fv(vertex)


class Renderer:
    def __init__(self) -> None:
        gl.glClearColor(0.043, 0.061, 0.095, 1)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_NORMALIZE)
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, (0.84, 0.84, 0.84, 1))
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, (0.43, 0.43, 0.48, 1))
        self.body = gl.glGenLists(1)
        self.stickers = {}
        self.texture = gl.glGenTextures(1)
        self.texture_size = (0, 0)
        self.make_meshes()

    def make_meshes(self) -> None:
        edge, bevel = 0.465, 0.409
        basis = np.eye(3)
        gl.glNewList(self.body, gl.GL_COMPILE)
        gl.glBegin(gl.GL_QUADS)
        for face, normal in NORMALS.items():
            n = np.array(normal)
            a, b = map(np.array, FACE_FRAMES[face])
            polygon([edge * n + bevel * (u * a + v * b)
                     for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], n)
        for a, b in combinations(range(3), 2):
            c = 3 - a - b
            for sa, sb in product((-1, 1), repeat=2):
                u, v, w = sa * basis[a], sb * basis[b], basis[c]
                first, second = edge * u + bevel * v, bevel * u + edge * v
                polygon([first - bevel * w, first + bevel * w,
                         second + bevel * w, second - bevel * w], u + v)
        gl.glEnd()
        gl.glBegin(gl.GL_TRIANGLES)
        for signs in product((-1, 1), repeat=3):
            normal = np.array(signs)
            polygon([bevel * normal + (edge - bevel) * signs[a] * basis[a]
                     for a in range(3)], normal)
        gl.glEnd()
        gl.glEndList()

        for face, normal in NORMALS.items():
            n = np.array(normal)
            a, b = map(np.array, FACE_FRAMES[face])
            shape = ((-.35, -.39), (.35, -.39), (.39, -.35), (.39, .35),
                     (.35, .39), (-.35, .39), (-.39, .35), (-.39, -.35))
            sticker = self.stickers[normal] = gl.glGenLists(1)
            gl.glNewList(sticker, gl.GL_COMPILE)
            gl.glBegin(gl.GL_POLYGON)
            polygon([0.469 * n + u * a + v * b for u, v in shape], n)
            gl.glEnd()
            gl.glEndList()

    def draw(self, cube: Cube, view: View, window_height: int,
             animation: tuple[tuple[int, int], float] | None,
             highlight: tuple[int, int] | None, hover: Hit | None) -> None:
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glViewport(0, window_height - view.height, view.width, view.height)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        limit = 0.1 * tan(radians(19))
        aspect = view.width / view.height
        gl.glFrustum(-limit * aspect, limit * aspect, -limit, limit, 0.1, 60)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, (-0.35, 0.8, 1, 0))
        gl.glTranslatef(0, 0, -view.distance)
        gl.glRotatef(view.pitch, 1, 0, 0)
        gl.glRotatef(view.yaw, 0, 1, 0)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)
        for point, stickers in cube.cubies.items():
            if point == (0, 0, 0):
                continue
            selected = highlight is not None and point[highlight[0]] == highlight[1]
            hovered = hover is not None and point == hover.cell
            gl.glPushMatrix()
            if animation:
                (axis, side), angle = animation
                if point[axis] == side:
                    gl.glRotatef(angle, *NORMALS[("R", "U", "F")[axis]])
            gl.glTranslatef(*point)
            gl.glColor3f(*( (0.12, 0.35, 0.44) if selected or hovered else (0.025, 0.031, 0.043)))
            gl.glCallList(self.body)
            for normal, color in stickers.items():
                rgb = COLORS[color]
                if selected or hovered:
                    rgb = tuple(0.74 * c + 0.26 * tint for c, tint in zip(rgb, (0.52, 0.95, 1.0)))
                gl.glColor3f(*rgb)
                gl.glCallList(self.stickers[normal])
            gl.glPopMatrix()
        gl.glDisable(gl.GL_LIGHTING)

    def overlay(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        gl.glViewport(0, 0, w, h)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        gl.glOrtho(0, w, h, 0, -1, 1)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        data = pygame.image.tobytes(surface, "RGBA")
        if (w, h) == self.texture_size:
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, w, h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)
        else:
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)
            self.texture_size = w, h
        gl.glColor3f(1, 1, 1)
        gl.glBegin(gl.GL_QUADS)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            gl.glTexCoord2f(u, v)
            gl.glVertex2f(u * w, v * h)
        gl.glEnd()
        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_DEPTH_TEST)


#include "vis/vis.h"

#include <glad/gl.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "core/timer.h"
#include "vis/vis_palette.h"

namespace {

struct Vertex {
    float x, y, z; 
    float r, g, b; 
};

const char* VERTEX_SHADER = R"(#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 col;
uniform mat4 mvp;
uniform float point_size;
out vec3 v_col;
void main() {
    gl_Position = mvp * vec4(pos, 1.0);
    gl_PointSize = point_size;
    v_col = col;
}
)";

const char* FRAGMENT_SHADER = R"(#version 330 core
in vec3 v_col;
out vec4 frag;
void main() {
    frag = vec4(v_col, 1.0);
}
)";

struct Mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};

Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int i = 0; i < 4; ++i)
                s += a.m[i * 4 + row] * b.m[col * 4 + i];
            r.m[col * 4 + row] = s;
        }
    return r;
}

Mat4 perspective(float fovy, float aspect, float near_z, float far_z) {
    const float f = 1.0f / std::tan(fovy / 2);
    Mat4 r;
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (far_z + near_z) / (near_z - far_z);
    r.m[11] = -1;
    r.m[14] = 2 * far_z * near_z / (near_z - far_z);
    r.m[15] = 0;
    return r;
}

Mat4 translate(float x, float y, float z) {
    Mat4 r;
    r.m[12] = x;
    r.m[13] = y;
    r.m[14] = z;
    return r;
}

Mat4 rotate_x(float a) {
    Mat4 r;
    r.m[5] = std::cos(a);
    r.m[6] = std::sin(a);
    r.m[9] = -std::sin(a);
    r.m[10] = std::cos(a);
    return r;
}

Mat4 rotate_y(float a) {
    Mat4 r;
    r.m[0] = std::cos(a);
    r.m[2] = -std::sin(a);
    r.m[8] = std::sin(a);
    r.m[10] = std::cos(a);
    return r;
}

struct Camera {
    float yaw = 0.6f, pitch = 0.4f, dist = 3.5f;
    bool dragging = false;
    double last_x = 0, last_y = 0;

    void reset() { *this = Camera{}; }
    Mat4 view() const { return translate(0, 0, -dist) * rotate_x(pitch) * rotate_y(yaw); }
};

Camera& camera_of(GLFWwindow* w) { return *static_cast<Camera*>(glfwGetWindowUserPointer(w)); }

void on_mouse_button(GLFWwindow* w, int button, int action, int) {
    Camera& cam = camera_of(w);
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        cam.dragging = action == GLFW_PRESS;
        glfwGetCursorPos(w, &cam.last_x, &cam.last_y);
    }
}

void on_cursor(GLFWwindow* w, double x, double y) {
    Camera& cam = camera_of(w);
    if (!cam.dragging)
        return;
    cam.yaw += static_cast<float>(x - cam.last_x) * 0.01f;
    cam.pitch = std::clamp(cam.pitch + static_cast<float>(y - cam.last_y) * 0.01f, -1.55f, 1.55f);
    cam.last_x = x;
    cam.last_y = y;
}

void on_scroll(GLFWwindow* w, double, double dy) {
    Camera& cam = camera_of(w);
    cam.dist = std::clamp(cam.dist * std::pow(0.9f, static_cast<float>(dy)), 0.3f, 30.0f);
}

void on_key(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT)
        return;
    Camera& cam = camera_of(w);
    switch (key) {
        case GLFW_KEY_ESCAPE:
        case GLFW_KEY_Q: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
        case GLFW_KEY_R: cam.reset(); break;
        default: break;
    }
}

std::string glfw_error;

void on_glfw_error(int, const char* description) { glfw_error = description; }

struct GlfwSession {
    GlfwSession() {
        glfwSetErrorCallback(on_glfw_error);
        if (!glfwInit())
            throw KMeansError("cannot open a window (GLFW: " + glfw_error + ")");
    }
    ~GlfwSession() { glfwTerminate(); }
};

GLuint compile_shader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        throw KMeansError(std::string("shader compilation failed: ") + log);
    }
    return s;
}

GLuint make_program() {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, VERTEX_SHADER);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, FRAGMENT_SHADER);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        throw KMeansError(std::string("shader linking failed: ") + log);
    }
    return p;
}

struct Mesh {
    GLuint vao = 0, vbo = 0;
    GLsizei count = 0;

    Mesh(const Vertex* data, std::size_t n) : count(static_cast<GLsizei>(n)) {
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(n * sizeof(Vertex)), data,
                     GL_STATIC_DRAW);
        if (glGetError() == GL_OUT_OF_MEMORY)
            throw KMeansError("not enough GPU memory for the OpenGL buffer (" +
                              std::to_string(n * sizeof(Vertex) >> 20) + " MB)");
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), nullptr);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(3 * sizeof(float)));
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glBindVertexArray(0);
    }
    ~Mesh() {
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    }
    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;

    void draw(GLenum mode) const {
        glBindVertexArray(vao);
        glDrawArrays(mode, 0, count);
    }
};

}  // namespace

void show_clusters(const Dataset& ds, const Result& r) {
    Phase prepare("Preparing visualization");

    // normalisation to [-1,1]
    double lo[3], hi[3];
    for (int j = 0; j < 3; ++j) {
        const double* x = ds.points.get() + static_cast<std::size_t>(j) * ds.n;
        const auto [mn, mx] = std::minmax_element(x, x + ds.n);
        lo[j] = *mn;
        hi[j] = *mx;
    }
    double center[3], extent = 0;
    for (int j = 0; j < 3; ++j) {
        center[j] = (lo[j] + hi[j]) / 2;
        extent = std::max(extent, hi[j] - lo[j]);
    }
    const double scale = extent > 0 ? 2 / extent : 1;
    auto to_vertex = [&](double x, double y, double z, const float* col) {
        return Vertex{static_cast<float>((x - center[0]) * scale),
                      static_cast<float>((y - center[1]) * scale),
                      static_cast<float>((z - center[2]) * scale), col[0], col[1], col[2]};
    };

    GlfwSession glfw;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    const std::string title = "KMeansVis - " + std::to_string(ds.n) + " points, " +
                              std::to_string(ds.k) + " clusters";
    GLFWwindow* window = glfwCreateWindow(1280, 800, title.c_str(), nullptr, nullptr);
    if (!window)
        throw KMeansError("cannot open a window (GLFW: " + glfw_error + ")");
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    if (!gladLoadGL(glfwGetProcAddress))
        throw KMeansError("cannot load OpenGL 3.3 functions");
    std::printf("  OpenGL: %s, %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                reinterpret_cast<const char*>(glGetString(GL_VERSION)));

    Camera cam;
    glfwSetWindowUserPointer(window, &cam);
    glfwSetMouseButtonCallback(window, on_mouse_button);
    glfwSetCursorPosCallback(window, on_cursor);
    glfwSetScrollCallback(window, on_scroll);
    glfwSetKeyCallback(window, on_key);

    GLuint program = make_program();
    const GLint u_mvp = glGetUniformLocation(program, "mvp");
    const GLint u_size = glGetUniformLocation(program, "point_size");

    // points coloured by cluster, uploaded once
    auto make_points = [&] {
        std::vector<Vertex> v(ds.n);
        for (std::size_t i = 0; i < ds.n; ++i)
            v[i] = to_vertex(ds.at(i, 0), ds.at(i, 1), ds.at(i, 2), PALETTE[r.labels[i]]);
        return v;
    };
    Mesh points(make_points().data(), ds.n);

    // centroids: white, bigger, on top
    const float white[3] = {1, 1, 1};
    std::vector<Vertex> cents;
    for (int c = 0; c < ds.k; ++c) {
        const double* p = r.centroids.get() + static_cast<std::size_t>(c) * 3;
        cents.push_back(to_vertex(p[0], p[1], p[2], white));
    }
    Mesh centroids(cents.data(), cents.size());
    prepare.finish("Visualization ready");

    std::printf("Showing clusters: drag with the left mouse button to rotate, scroll to zoom,\n"
                "  R resets the view, Esc or Q closes\n");
    std::fflush(stdout);

    glEnable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(program);
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        const float aspect = h > 0 ? static_cast<float>(w) / h : 1.0f;
        const Mat4 mvp = perspective(0.8f, aspect, 0.05f, 100.0f) * cam.view();
        glUniformMatrix4fv(u_mvp, 1, GL_FALSE, mvp.m);

        glClearColor(0.08f, 0.08f, 0.10f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);

        glUniform1f(u_size, 2);
        points.draw(GL_POINTS);

        glDisable(GL_DEPTH_TEST);  // centroids always visible
        glUniform1f(u_size, 10);
        centroids.draw(GL_POINTS);

        glfwSwapBuffers(window);
    }
    glDeleteProgram(program);
}

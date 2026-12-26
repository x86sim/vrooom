// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#version 450
#extension GL_ARB_shader_viewport_layer_array : require

layout(location = 0) out vec3 vColor;

void main() {
    // Fullscreen triangle; instance index selects the framebuffer layer.
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.5, 1.0);
    gl_Layer = gl_InstanceIndex;
    if (gl_InstanceIndex == 0) {
        vColor = vec3(1.0, 0.0, 0.0);
    } else if (gl_InstanceIndex == 1) {
        vColor = vec3(0.0, 1.0, 0.0);
    } else {
        // Layer 2 is outside a 2-layer framebuffer and must be discarded.
        vColor = vec3(1.0, 1.0, 0.0);
    }
}

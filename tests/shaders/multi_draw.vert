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
#version 460
layout(set = 0, binding = 0) buffer Out { uint o[]; };
layout(location = 0) flat out uint slot;
void main() {
    // Two instances from firstInstance = 3: one slot per (DrawIndex, instance).
    slot = gl_DrawID * 2 + gl_InstanceIndex - 3;
    atomicMax(o[slot], uint(gl_VertexIndex) + 1u);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_PointSize = 1.0;
}

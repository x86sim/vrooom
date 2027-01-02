# Security Policy

## Project Status & Scope

VROOOM is an experimental personal software Vulkan 1.4 driver — it is **not**
an officially supported Google product and is **not** intended as a production
security boundary.

- **Default build**: Like any standard Vulkan ICD, VROOOM assumes trusted host
  API callers (valid handles, host memory pointers, `VK_EXT_descriptor_buffer`
  contents, and local applications). Do not enable `VK_EXT_descriptor_buffer`
  for untrusted workloads.
- **Hardened build (`--features hardened`)**: Adds best-effort runtime bounds,
  pointer-range, and loop-fuel checks for untrusted shader inputs, provided
  as-is without security guarantees. Under `--features hardened`:
  - `VK_EXT_descriptor_buffer` is omitted (and all
    `VkPhysicalDeviceDescriptorBufferFeaturesEXT` bits report `VK_FALSE`) so
    `vkGetDescriptorEXT` cannot disclose host virtual addresses in raw POD image
    descriptors.
  - `VK_EXT_external_memory_host` is omitted and host-pointer imports are
    rejected so untrusted callers cannot alias arbitrary host virtual memory.
  - `VROOOM_PERF_MAP=1` is disabled so `/tmp/perf-<pid>.map` cannot leak JIT
    code addresses or allow symlink/file-clobber attacks in `/tmp`.
  - `VkPipelineCache` machine-code persistence (`VRMCAC02`) falls back to
    keys-only serialization/import so untrusted cache blobs can never inject
    executable code into `JitArenaPool`.
  - `VK_KHR_cooperative_matrix` remains enabled with robust per-element OOB
    clamping, `validate_device_addr_range` checks on BDA pointers, and a 1 MiB
    per-shader cooperative-matrix stack/spill cap.

## Reporting Issues

- **Code bugs, crashes, or safety issues in VROOOM**: Please open a regular
  [GitHub issue](https://github.com/google/vrooom/issues) (or a pull request)
  with a minimal reproducer.
- **Repository or supply-chain issues** (e.g., GitHub Actions workflows or
  repository configuration): Please use <https://g.co/vulnz>.

## Bug Bounty Eligibility

Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
As an experimental repository, product vulnerabilities in VROOOM are not
eligible for monetary rewards.

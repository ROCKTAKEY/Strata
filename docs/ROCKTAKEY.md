# ROCKTAKEY’s Strata fork

This fork builds on [Strata v0.2.48](https://github.com/Niko1221/Strata/releases/tag/v0.2.48).
It changes how NemoChonk Compact processes prompts, selects attention positions
and generates tokens on AMD RDNA 3 GPUs. It also adds optional settings for
Qwen3.8 Flash Next.

## Run with Guix and lllmmm

With the [roquix channel](https://github.com/ROCKTAKEY/roquix) enabled, run
the GPU self-test and open a shell with both programs.

```sh
guix shell strata-hip-rocktakey -- strata-device --selftest
guix shell lllmmm strata-hip-rocktakey
```

The upstream and fork packages install the same command names. Run lllmmm
from this shell so it finds the fork’s `strata-server` on `PATH`.

Set `executable = "strata-server"` in the model entry in `lllmmm.toml`.
In the JSON file named by that entry’s `config_file`, set `exe` to the
engine for the model.

| Model | JSON `exe` |
| --- | --- |
| Qwen3.8 Flash Next | `strata` |
| NemoChonk | `strata-nemochonk` |
| Muse Glimmer | `strata-glimmer` |

## Qwen3.8 Flash Next options

All four options are off by default. Add the ones you need to the model
JSON’s existing `env` object. For example, to reuse a long document across
questions, add this entry and restart lllmmm.

```json
{
  "env": {
    "STRATA_DOCUMENT_PREFIX": "1"
  }
}
```

- **`STRATA_DOCUMENT_PREFIX`** saves a checkpoint for a long prompt. If you
  send the same document with a different question at the end, the engine
  can reuse the matching tokens at the beginning. Staying in the same chat
  alone does not guarantee reuse. The first question can take longer.
  An explicit client prefix takes priority until the server restarts.
- **`STRATA_PACKED_READ`** reads packed experts from `experts.bin` directly
  into pageable RAM on Linux. Use `--resident-experts` and set
  `STRATA_RESIDENT_PIN` to `"0"`. If a read fails or returns too few bytes,
  the engine retries the layer through the mapped file. This option does
  not apply to GGUF files.
- **`STRATA_CPU_IQ3S_EXACT1`** selects the single-token CPU implementation
  for IQ3_S gate and up projections when AVX2 is available and AVX-512 is
  inactive. An explicit multi-token threshold still applies.
- **`STRATA_STAGER_OFF_HOST`** asks Linux to run prompt copy threads on a
  different CPU from the host thread when possible. Explicit thread
  placement settings take priority.

Use the string `"1"` to enable each option. See the [settings reference](DETAILS.md)
for related engine and server controls.

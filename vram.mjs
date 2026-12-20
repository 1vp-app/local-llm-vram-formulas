import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PRESETS = JSON.parse(
  fs.readFileSync(path.join(__dirname, "presets.json"), "utf8")
);

/**
 * Estimate local LLM VRAM / unified memory footprint in GB (decimal gigabytes / GiB-aligned).
 * Interactive web UI & full derivation: https://1vp.app/tools/local-llm-vram-calculator/
 */
export function estimateVramGB({
  modelId = "14B",
  quant = "Q4_K_M",
  contextTokens = 8192,
  kvPrecision = "FP16",
  engramOffload = false,
} = {}) {
  const model = PRESETS.models.find((m) => m.id === modelId);
  if (!model) throw new Error(`Unknown model preset: ${modelId}`);
  const bpp = PRESETS.quantBytesPerParam[quant];
  if (!bpp) throw new Error(`Unknown quantization: ${quant}`);
  const kvBytes = PRESETS.kvBytesPerElement[kvPrecision];
  if (!kvBytes) throw new Error(`Unknown KV precision: ${kvPrecision}`);

  let weightGB = (model.paramsB * 1e9 * bpp) / 1e9;
  if (engramOffload && model.engramOffloadReduction > 0) {
    weightGB *= 1 - model.engramOffloadReduction;
  }

  // Per-token KV cache = 2 (K + V) * layers * num_key_value_heads * head_dim * kvBytes
  const kvGB =
    (2 * model.layers * model.kvHeads * model.headDim * kvBytes * contextTokens) /
    (1024 ** 3);

  const runtimeGB = PRESETS.runtimeMarginGB;
  const totalGB = weightGB + kvGB + runtimeGB;
  const minUnifiedRamGB = totalGB / PRESETS.unifiedMemoryPracticalCapRatio;

  return {
    modelId,
    quant,
    contextTokens,
    kvPrecision,
    engramOffload,
    weightGB: Number(weightGB.toFixed(2)),
    kvGB: Number(kvGB.toFixed(2)),
    runtimeGB,
    totalGB: Number(totalGB.toFixed(2)),
    minUnifiedRamGB: Number(minUnifiedRamGB.toFixed(1)),
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  console.table(
    ["7B", "14B", "32B", "70B", "Qwen4-35B-A3B"].map((id) =>
      estimateVramGB({
        modelId: id,
        quant: "Q4_K_M",
        contextTokens: 8192,
        kvPrecision: "FP16",
        engramOffload: id === "Qwen4-35B-A3B",
      })
    )
  );
}

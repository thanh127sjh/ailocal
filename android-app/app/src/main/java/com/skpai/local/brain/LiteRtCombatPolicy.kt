package com.skpai.local.brain

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/**
 * LiteRT 2.5.0 CompiledModel wrapper targeting Snapdragon 865 Adreno 650 GPU with automatic CPU fallback.
 * Supports hot-reloading combat_policy.tflite from /storage/emulated/0/Documents/SKP_AI/models/.
 */
class LiteRtCombatPolicy {
    private var compiledModel: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var frameInputIndex = 0
    private var auxInputIndex = 1
    private var joyOutputIndex = 0
    private var btnOutputIndex = 1

    @Volatile
    var activeAccelerator: String = "UNLOADED"
        private set

    @Volatile
    var lastInferenceMs: Float = 0f
        private set

    @Volatile
    var lastError: String? = null
        private set

    fun isLoaded(): Boolean = compiledModel != null && inputBuffers.size >= 2 && outputBuffers.size >= 2

    @Synchronized
    fun loadFromFile(modelFile: File): Boolean {
        close()
        if (!modelFile.exists() || !modelFile.canRead()) {
            activeAccelerator = "MISSING_MODEL"
            lastError = "Model not found: ${modelFile.absolutePath}"
            return false
        }

        return try {
            val model = try {
                val gpuModel = CompiledModel.create(
                    modelFile.absolutePath,
                    CompiledModel.Options(Accelerator.GPU)
                )
                activeAccelerator = "GPU"
                gpuModel
            } catch (_: Throwable) {
                val cpuModel = CompiledModel.create(
                    modelFile.absolutePath,
                    CompiledModel.Options(Accelerator.CPU)
                )
                activeAccelerator = "CPU_FALLBACK"
                cpuModel
            }

            val ins = model.createInputBuffers()
            val outs = model.createOutputBuffers()
            if (ins.size < 2 || outs.size < 2) {
                ins.forEach { it.close() }
                outs.forEach { it.close() }
                model.close()
                activeAccelerator = "SCHEMA_MISMATCH"
                lastError = "Expected 2 inputs & 2 outputs, got in=${ins.size}, out=${outs.size}"
                return false
            }

            // Detect buffer ordering safely by attempting probe read sizes
            val out0Len = runCatching { outs[0].readFloat().size }.getOrDefault(17)
            if (out0Len == 7) {
                btnOutputIndex = 0
                joyOutputIndex = 1
            } else {
                joyOutputIndex = 0
                btnOutputIndex = 1
            }

            // Detect input ordering by probing buffer sizes
            val in0Len = runCatching { ins[0].readFloat().size }.getOrDefault(128 * 224 * 12)
            if (in0Len == 9) {
                auxInputIndex = 0
                frameInputIndex = 1
            } else {
                frameInputIndex = 0
                auxInputIndex = 1
            }

            compiledModel = model
            inputBuffers = ins
            outputBuffers = outs
            lastError = null
            true
        } catch (t: Throwable) {
            activeAccelerator = "LOAD_ERROR"
            lastError = t.message ?: t.javaClass.simpleName
            close()
            false
        }
    }

    @Synchronized
    fun predict(stackedFrames: FloatArray, auxState9: FloatArray): CombatAction {
        val model = compiledModel ?: return CombatAction.IDLE
        if (inputBuffers.size < 2 || outputBuffers.size < 2) return CombatAction.IDLE

        val startNs = System.nanoTime()
        return try {
            inputBuffers[frameInputIndex].writeFloat(stackedFrames)
            inputBuffers[auxInputIndex].writeFloat(auxState9)
            model.run(inputBuffers, outputBuffers)

            val joyProbs = outputBuffers[joyOutputIndex].readFloat()
            val btnProbs = outputBuffers[btnOutputIndex].readFloat()
            lastInferenceMs = (System.nanoTime() - startNs) / 1_000_000f
            CombatAction.fromModelOutput(joyProbs, btnProbs)
        } catch (t: Throwable) {
            lastError = t.message
            CombatAction.IDLE
        }
    }

    @Synchronized
    fun close() {
        inputBuffers.forEach { runCatching { it.close() } }
        outputBuffers.forEach { runCatching { it.close() } }
        inputBuffers = emptyList()
        outputBuffers = emptyList()
        runCatching { compiledModel?.close() }
        compiledModel = null
        if (activeAccelerator == "GPU" || activeAccelerator == "CPU_FALLBACK") {
            activeAccelerator = "UNLOADED"
        }
    }
}

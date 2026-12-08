package com.wat.cycletracker.ml

import android.content.Context
import kotlin.math.exp

/**
 * Tryb pracy pipeline'u ML w zależności od liczby danych użytkowniczki
 * oraz dostępności globalnego modelu z assets/global_models.json.
 */
enum class ModelAdaptationMode(val label: String) {
    /** 1–3 miesiączki (< 3 pełne cykle): estymacja z rozkładu populacyjnego + historia własna. */
    POPULATION_PRIOR("Model populacyjny (startowy)"),

    /** 4–5 miesiączek (0–1 próbka lokalna): czysty model globalny z global_models.json. */
    GLOBAL_PRETRAINED("Model globalny (gotowy)"),

    /** >= 6 miesiączek (>= 2 próbki): model globalny douczony (fine-tuning) na danych użytkowniczki. */
    FINE_TUNED("Fine-tuning (globalny → lokalny)"),

    /** Tryb awaryjny, gdy brak pliku global_models.json. */
    LOCAL_ONLY("Model lokalny")
}

sealed class GlobalTreeNode {
    data class Leaf(val value: Double) : GlobalTreeNode()

    data class Split(
        val featureIndex: Int,
        val threshold: Double,
        val left: GlobalTreeNode,
        val right: GlobalTreeNode
    ) : GlobalTreeNode()

    fun predict(features: DoubleArray): Double {
        var current: GlobalTreeNode = this
        while (current is Split) {
            val value = features.getOrElse(current.featureIndex) { 0.0 }
            current = if (value <= current.threshold) current.left else current.right
        }
        return (current as Leaf).value
    }
}

class GlobalLinearModel(
    val weights8: DoubleArray,
    val bias: Double
) {
    init {
        require(weights8.size == CycleFeatureExtractor.FEATURE_COUNT) {
            "Oczekiwano ${CycleFeatureExtractor.FEATURE_COUNT} wag globalnych."
        }
    }

    fun toLinearRegressionState(): LinearRegressionState =
        LinearRegressionState(weights = weights8.copyOf(), bias = bias)

    fun predict(features: DoubleArray): Double {
        var sum = bias
        for (i in weights8.indices) {
            sum += weights8[i] * features[i]
        }
        return if (sum.isFinite()) sum.coerceIn(15.0, 60.0) else 28.0
    }
}

class GlobalRandomForestModel(
    val trees: List<GlobalTreeNode>
) {
    fun predict(features: DoubleArray): Double {
        if (trees.isEmpty()) return 28.0
        var sum = 0.0
        for (tree in trees) {
            sum += tree.predict(features)
        }
        val mean = sum / trees.size
        return if (mean.isFinite()) mean.coerceIn(15.0, 60.0) else 28.0
    }
}

class GlobalGradientBoostingModel(
    val initialPrediction: Double,
    val learningRate: Double,
    val trees: List<GlobalTreeNode>
) {
    fun predict(features: DoubleArray): Double {
        var prediction = initialPrediction
        for (tree in trees) {
            prediction += learningRate * tree.predict(features)
        }
        return if (prediction.isFinite()) prediction.coerceIn(15.0, 60.0) else 28.0
    }
}

data class PopulationPriors(
    val meanCycleLength: Double,
    val stdCycleLength: Double,
    val medianCycleLength: Double,
    val meanLutealPhase: Double,
    val stdLutealPhase: Double,
    val meanMensesLength: Double
)

data class BbtOvulationAssessment(
    val postOvulationProbability: Double,
    val isPostOvulation: Boolean,
    val threshold: Double,
    val estimatedLutealPhaseDays: Double
)

class GlobalBbtOvulationDetector(
    val weights: DoubleArray,
    val bias: Double,
    val threshold: Double,
    val simpleDeltaThresholdCelsius: Double
) {
    fun assess(
        recentCentered: Double,
        deltaBbt: Double,
        meanLutealPhase: Double
    ): BbtOvulationAssessment {
        val logit = weights[0] * recentCentered + weights[1] * deltaBbt + bias
        val probability = (1.0 / (1.0 + exp(-logit))).coerceIn(0.0, 1.0)
        return BbtOvulationAssessment(
            postOvulationProbability = probability,
            isPostOvulation = probability >= threshold,
            threshold = threshold,
            estimatedLutealPhaseDays = meanLutealPhase
        )
    }
}

data class GlobalModelsBundle(
    val schemaVersion: Int,
    val datasetName: String,
    val samplesTotal: Int,
    val uniqueClientsUsed: Int,
    val bestGlobalModelName: String,
    val linearModel: GlobalLinearModel,
    val randomForestModel: GlobalRandomForestModel,
    val gradientBoostingModel: GlobalGradientBoostingModel,
    val populationPriors: PopulationPriors,
    val bbtDetector: GlobalBbtOvulationDetector?
)

/**
 * Ładuje i buforuje pretrenowane modele globalne z pliku `app/src/main/assets/global_models.json`.
 * Używa lekkiego parsera JSON w czystym Kotlinie, dzięki czemu działa identycznie na Androidzie
 * i w testach jednostkowych JVM (bez zewnętrznych bibliotek).
 */
object GlobalModelsLoader {

    const val DEFAULT_ASSET_NAME = "global_models.json"

    @Volatile
    private var cachedBundle: GlobalModelsBundle? = null

    fun loadFromAssets(
        context: Context,
        assetName: String = DEFAULT_ASSET_NAME
    ): GlobalModelsBundle? {
        cachedBundle?.let { return it }
        return synchronized(this) {
            cachedBundle?.let { return@synchronized it }
            runCatching {
                val jsonText = context.applicationContext.assets
                    .open(assetName)
                    .bufferedReader(Charsets.UTF_8)
                    .use { it.readText() }
                parseFromJson(jsonText).also { cachedBundle = it }
            }.getOrNull()
        }
    }

    fun parseFromJson(jsonText: String): GlobalModelsBundle {
        val root = SimpleJsonParser(jsonText).parseObject()
        val schemaVersion = root.reqInt("schema_version")

        val cycleSection = root.reqObject("cycle_length_global_models")
        val datasetName = cycleSection.optString("dataset") ?: DEFAULT_ASSET_NAME
        val samplesTotal = cycleSection.optInt("samples_total") ?: 0
        val uniqueClientsUsed = cycleSection.optInt("unique_clients_used") ?: 0

        val bestKey = cycleSection.optString("best_model_by_val_mae") ?: "linear_ridge"
        val bestModelName = when (bestKey) {
            "random_forest" -> ModelTrainer.FOREST
            "gradient_boosting" -> ModelTrainer.BOOSTING
            else -> ModelTrainer.LINEAR
        }

        val exported = cycleSection.reqObject("exported_models")

        val linearObj = exported.reqObject("linear_ridge")
        val weights8 = linearObj.reqDoubleArray("weights_8_kotlin")
        val linearBias = linearObj.reqDouble("bias")
        val linearModel = GlobalLinearModel(weights8 = weights8, bias = linearBias)

        val rfObj = exported.reqObject("random_forest")
        val rfTrees = rfObj.reqArray("trees").map { parseTreeNode(it.asObject()) }
        val randomForestModel = GlobalRandomForestModel(trees = rfTrees)

        val gbObj = exported.reqObject("gradient_boosting")
        val gbInit = gbObj.reqDouble("initial_prediction")
        val gbLr = gbObj.reqDouble("learning_rate")
        val gbTrees = gbObj.reqArray("trees").map { parseTreeNode(it.asObject()) }
        val gradientBoostingModel = GlobalGradientBoostingModel(
            initialPrediction = gbInit,
            learningRate = gbLr,
            trees = gbTrees
        )

        val priorsObj = cycleSection.reqObject("population_priors")
        val priors = PopulationPriors(
            meanCycleLength = priorsObj.reqDouble("mean_cycle_length"),
            stdCycleLength = priorsObj.reqDouble("std_cycle_length"),
            medianCycleLength = priorsObj.reqDouble("median_cycle_length"),
            meanLutealPhase = priorsObj.reqDouble("mean_luteal_phase"),
            stdLutealPhase = priorsObj.reqDouble("std_luteal_phase"),
            meanMensesLength = priorsObj.reqDouble("mean_menses_length")
        )

        val bbtDetector = root.optObject("bbt_post_ovulation_detector")
            ?.optObject("exported_model")
            ?.let { bbtObj ->
                val bbtWeights = bbtObj.reqDoubleArray("weights")
                if (bbtWeights.size >= 2) {
                    GlobalBbtOvulationDetector(
                        weights = doubleArrayOf(bbtWeights[0], bbtWeights[1]),
                        bias = bbtObj.reqDouble("bias"),
                        threshold = bbtObj.reqDouble("threshold"),
                        simpleDeltaThresholdCelsius = bbtObj.optDouble("simple_delta_bbt_threshold_celsius") ?: 0.15
                    )
                } else {
                    null
                }
            }

        return GlobalModelsBundle(
            schemaVersion = schemaVersion,
            datasetName = datasetName,
            samplesTotal = samplesTotal,
            uniqueClientsUsed = uniqueClientsUsed,
            bestGlobalModelName = bestModelName,
            linearModel = linearModel,
            randomForestModel = randomForestModel,
            gradientBoostingModel = gradientBoostingModel,
            populationPriors = priors,
            bbtDetector = bbtDetector
        )
    }

    private fun parseTreeNode(node: Map<String, Any?>): GlobalTreeNode {
        if (node.containsKey("value")) {
            return GlobalTreeNode.Leaf(node.reqDouble("value"))
        }
        return GlobalTreeNode.Split(
            featureIndex = node.reqInt("feature"),
            threshold = node.reqDouble("threshold"),
            left = parseTreeNode(node.reqObject("left")),
            right = parseTreeNode(node.reqObject("right"))
        )
    }
}

// ==========================================
// LEKKI PARSER JSON (CZYSTY KOTLIN, ZERO ZALEŻNOŚCI)
// ==========================================

private class SimpleJsonParser(private val text: String) {
    private var pos = 0

    fun parseObject(): Map<String, Any?> {
        skipWhitespace()
        val result = readObject()
        skipWhitespace()
        return result
    }

    private fun readValue(): Any? {
        skipWhitespace()
        if (pos >= text.length) error("Nieoczekiwany koniec JSON.")
        return when (text[pos]) {
            '{' -> readObject()
            '[' -> readArray()
            '"' -> readString()
            't' -> {
                expectLiteral("true")
                true
            }
            'f' -> {
                expectLiteral("false")
                false
            }
            'n' -> {
                expectLiteral("null")
                null
            }
            else -> readNumber()
        }
    }

    private fun readObject(): Map<String, Any?> {
        expectChar('{')
        skipWhitespace()
        val map = LinkedHashMap<String, Any?>()
        if (peekChar() == '}') {
            pos++
            return map
        }
        while (true) {
            skipWhitespace()
            val key = readString()
            skipWhitespace()
            expectChar(':')
            val value = readValue()
            map[key] = value
            skipWhitespace()
            when (peekChar()) {
                ',' -> pos++
                '}' -> {
                    pos++
                    return map
                }
                else -> error("Oczekiwano ',' lub '}' na pozycji $pos.")
            }
        }
    }

    private fun readArray(): List<Any?> {
        expectChar('[')
        skipWhitespace()
        val list = ArrayList<Any?>()
        if (peekChar() == ']') {
            pos++
            return list
        }
        while (true) {
            list.add(readValue())
            skipWhitespace()
            when (peekChar()) {
                ',' -> pos++
                ']' -> {
                    pos++
                    return list
                }
                else -> error("Oczekiwano ',' lub ']' na pozycji $pos.")
            }
        }
    }

    private fun readString(): String {
        expectChar('"')
        val sb = StringBuilder()
        while (pos < text.length) {
            val ch = text[pos++]
            if (ch == '"') return sb.toString()
            if (ch == '\\') {
                if (pos >= text.length) error("Niepoprawny znak ucieczki w JSON.")
                when (val esc = text[pos++]) {
                    '"', '\\', '/' -> sb.append(esc)
                    'b' -> sb.append('\b')
                    'f' -> sb.append('\u000C')
                    'n' -> sb.append('\n')
                    'r' -> sb.append('\r')
                    't' -> sb.append('\t')
                    'u' -> {
                        val hex = text.substring(pos, pos + 4)
                        pos += 4
                        sb.append(hex.toInt(16).toChar())
                    }
                    else -> error("Nieznany znak ucieczki \\$esc na pozycji $pos.")
                }
            } else {
                sb.append(ch)
            }
        }
        error("Niezamknięty ciąg znaków w JSON.")
    }

    private fun readNumber(): Number {
        val start = pos
        if (pos < text.length && text[pos] == '-') pos++
        while (pos < text.length && text[pos] in '0'..'9') pos++
        var isFloating = false
        if (pos < text.length && text[pos] == '.') {
            isFloating = true
            pos++
            while (pos < text.length && text[pos] in '0'..'9') pos++
        }
        if (pos < text.length && (text[pos] == 'e' || text[pos] == 'E')) {
            isFloating = true
            pos++
            if (pos < text.length && (text[pos] == '+' || text[pos] == '-')) pos++
            while (pos < text.length && text[pos] in '0'..'9') pos++
        }
        val raw = text.substring(start, pos)
        return if (isFloating) {
            raw.toDouble()
        } else {
            raw.toLongOrNull() ?: raw.toDouble()
        }
    }

    private fun expectLiteral(literal: String) {
        if (!text.startsWith(literal, pos)) {
            error("Oczekiwano '$literal' na pozycji $pos.")
        }
        pos += literal.length
    }

    private fun expectChar(expected: Char) {
        if (pos >= text.length || text[pos] != expected) {
            error("Oczekiwano '$expected' na pozycji $pos.")
        }
        pos++
    }

    private fun peekChar(): Char? = if (pos < text.length) text[pos] else null

    private fun skipWhitespace() {
        while (pos < text.length && text[pos].isWhitespace()) {
            pos++
        }
    }
}

@Suppress("UNCHECKED_CAST")
private fun Any?.asObject(): Map<String, Any?> =
    this as? Map<String, Any?> ?: error("Oczekiwano obiektu JSON.")

@Suppress("UNCHECKED_CAST")
private fun Map<String, Any?>.reqObject(key: String): Map<String, Any?> =
    this[key] as? Map<String, Any?> ?: error("Brak obiektu '$key' w JSON.")

@Suppress("UNCHECKED_CAST")
private fun Map<String, Any?>.optObject(key: String): Map<String, Any?>? =
    this[key] as? Map<String, Any?>

@Suppress("UNCHECKED_CAST")
private fun Map<String, Any?>.reqArray(key: String): List<Any?> =
    this[key] as? List<Any?> ?: error("Brak tablicy '$key' w JSON.")

private fun Map<String, Any?>.reqDouble(key: String): Double =
    (this[key] as? Number)?.toDouble() ?: error("Brak liczby '$key' w JSON.")

private fun Map<String, Any?>.optDouble(key: String): Double? =
    (this[key] as? Number)?.toDouble()

private fun Map<String, Any?>.reqInt(key: String): Int =
    (this[key] as? Number)?.toInt() ?: error("Brak liczby całkowitej '$key' w JSON.")

private fun Map<String, Any?>.optInt(key: String): Int? =
    (this[key] as? Number)?.toInt()

private fun Map<String, Any?>.optString(key: String): String? =
    this[key] as? String

private fun Map<String, Any?>.reqDoubleArray(key: String): DoubleArray =
    reqArray(key).map { (it as? Number)?.toDouble() ?: error("Nieprawidłowa liczba w '$key'.") }
        .toDoubleArray()

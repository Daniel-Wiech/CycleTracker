package com.wat.cycletracker.ml

import android.content.Context
import com.wat.cycletracker.data.DatabaseProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import kotlin.math.roundToLong

data class ModelPrediction(
    val modelName: String,
    val predictedCycleLength: Double,
    val predictedPeriodDate: LocalDate,
    val mae: Double?,
    val rmse: Double?,
    val r2: Double?
)

data class CyclePredictionResult(
    val predictedCycleLength: Double?,
    val predictedPeriodDate: LocalDate?,
    val latestPeriodStart: LocalDate?,
    val trainingCycles: Int,
    val validationMae: Double?,
    val baselineMae: Double?,
    val message: String,
    val modelPredictions: List<ModelPrediction> = emptyList(),
    val bestModelName: String? = null,
    val validationCycles: Int = 0
)

class CyclePredictionRepository(context: Context) {
    private val database = DatabaseProvider.getDatabase(context.applicationContext)
    private val periodDao = database.periodDao()
    private val temperatureDao = database.temperatureDao()
    private val trainer = ModelTrainer()
    private val extractor = CycleFeatureExtractor()

    suspend fun getPrediction(today: LocalDate = LocalDate.now()): CyclePredictionResult =
        withContext(Dispatchers.Default) {
            try {
                val periods = periodDao.getAll()
                val temperatures = temperatureDao.getAll()

                val latestStart = periods
                    .map {
                        Instant.ofEpochMilli(it.startDate)
                            .atZone(ZoneId.systemDefault())
                            .toLocalDate()
                    }
                    .filter { !it.isAfter(today) }
                    .maxOrNull()

                if (latestStart == null) {
                    return@withContext emptyResult("Brak zapisanych miesiączek.")
                }

                val trained = trainer.trainAllModels(periods, temperatures)
                val linear = trained.model
                val forest = trained.randomForest
                val boosting = trained.gradientBoosting

                if (linear == null || forest == null || boosting == null) {
                    return@withContext emptyResult(
                        message = "Za mało danych do treningu ML. Potrzeba przynajmniej pięciu początków miesiączek.",
                        latestStart = latestStart,
                        trainingCycles = trained.trainingCycles
                    )
                }

                val features = extractor.createCurrentFeatures(
                    periods = periods,
                    temperatures = temperatures,
                    today = today
                ) ?: return@withContext emptyResult(
                    message = "Nie można przygotować cech bieżącego cyklu.",
                    latestStart = latestStart,
                    trainingCycles = trained.trainingCycles
                )

                val metricsByName = trained.metrics.associateBy { it.modelName }
                val outputs = listOf(
                    ModelTrainer.LINEAR to linear.predict(features),
                    ModelTrainer.FOREST to forest.predict(features),
                    ModelTrainer.BOOSTING to boosting.predict(features)
                ).map { (name, length) ->
                    val metrics = metricsByName[name]
                    ModelPrediction(
                        modelName = name,
                        predictedCycleLength = length,
                        predictedPeriodDate = latestStart.plusDays(length.roundToLong()),
                        mae = metrics?.mae,
                        rmse = metrics?.rmse,
                        r2 = metrics?.r2
                    )
                }

                val chosen = outputs.firstOrNull {
                    it.modelName == trained.bestModelName
                } ?: outputs.first()

                val message = when {
                    trained.bestModelName == null ->
                        "Za mało danych do walidacji. Pokazano prognozę startową regresji."
                    chosen.predictedPeriodDate.isBefore(today) ->
                        "Szacowana data już minęła. Sprawdź kompletność historii."
                    else -> "Prognoza została obliczona."
                }

                CyclePredictionResult(
                    predictedCycleLength = chosen.predictedCycleLength,
                    predictedPeriodDate = chosen.predictedPeriodDate,
                    latestPeriodStart = latestStart,
                    trainingCycles = trained.trainingCycles,
                    validationMae = if (trained.bestModelName == null) null else chosen.mae,
                    baselineMae = trained.baselineMae,
                    message = message,
                    modelPredictions = outputs,
                    bestModelName = trained.bestModelName,
                    validationCycles = trained.validationCycles
                )
            } catch (e: CancellationException) {
                // Anulowanie przez Compose jest prawidłowe; nie ukrywamy go jako błędu ML.
                throw e
            } catch (e: Exception) {
                emptyResult("Błąd predykcji: ${e.localizedMessage}")
            }
        }

    private fun emptyResult(
        message: String,
        latestStart: LocalDate? = null,
        trainingCycles: Int = 0
    ): CyclePredictionResult = CyclePredictionResult(
        predictedCycleLength = null,
        predictedPeriodDate = null,
        latestPeriodStart = latestStart,
        trainingCycles = trainingCycles,
        validationMae = null,
        baselineMae = null,
        message = message
    )
}

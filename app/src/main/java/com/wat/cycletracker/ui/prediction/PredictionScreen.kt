package com.wat.cycletracker.ui.prediction

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.wat.cycletracker.ml.BbtOvulationAssessment
import com.wat.cycletracker.ml.CurrentFeaturesSummary
import com.wat.cycletracker.ml.CyclePredictionResult
import com.wat.cycletracker.ml.CycleStatistics
import com.wat.cycletracker.ml.DailyBbtPoint
import com.wat.cycletracker.ml.FutureCycleForecast
import com.wat.cycletracker.ml.HistoricalCyclePoint
import com.wat.cycletracker.ml.ModelAdaptationMode
import com.wat.cycletracker.ml.ModelPrediction
import com.wat.cycletracker.ml.ModelTrainer
import com.wat.cycletracker.ml.ValidationCyclePoint
import com.wat.cycletracker.ui.theme.CycleTrackerTheme
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.roundToInt

private val polishLocale = Locale.forLanguageTag("pl-PL")
private val fullDateFormat = DateTimeFormatter.ofPattern("dd.MM.yyyy")
private val shortDateFormat = DateTimeFormatter.ofPattern("dd.MM")
private val monthYearShortFormat = DateTimeFormatter.ofPattern("MM.yy")

private val ColorLinear = Color(0xFF4FC3F7)
private val ColorForest = Color(0xFF81C784)
private val ColorBoosting = Color(0xFFFFB74D)
private val ColorBaseline = Color(0xFFCE93D8)
private val ColorBbt = Color(0xFFFF8A65)

private fun fmt2(value: Double): String = String.format(polishLocale, "%.2f", value)
private fun fmt1(value: Double): String = String.format(polishLocale, "%.1f", value)
private fun fmtSigned1(value: Double): String = String.format(polishLocale, "%+.1f", value)
private fun fmtSigned2(value: Double): String = String.format(polishLocale, "%+.2f", value)

private fun modelColor(modelName: String): Color = when (modelName) {
    ModelTrainer.LINEAR -> ColorLinear
    ModelTrainer.FOREST -> ColorForest
    ModelTrainer.BOOSTING -> ColorBoosting
    else -> ColorBaseline
}

private fun shortModelName(modelName: String): String = when (modelName) {
    ModelTrainer.LINEAR -> "Regresja"
    ModelTrainer.FOREST -> "Forest"
    ModelTrainer.BOOSTING -> "Boosting"
    else -> modelName
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PredictionScreen(
    prediction: CyclePredictionResult?,
    loading: Boolean,
    error: String?,
    onBack: () -> Unit,
    onRefresh: () -> Unit,
    today: LocalDate = LocalDate.now()
) {
    BackHandler(onBack = onBack)

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            "Predykcja i statystyki",
                            style = MaterialTheme.typography.titleLarge
                        )
                        Text(
                            "Analiza cykli i modeli ML",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = "Wróć"
                        )
                    }
                },
                actions = {
                    IconButton(onClick = onRefresh, enabled = !loading) {
                        Icon(
                            imageVector = Icons.Filled.Refresh,
                            contentDescription = "Odśwież predykcję"
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface
                )
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            when {
                loading -> LoadingCard()
                error != null -> StatusMessageCard(
                    title = "Błąd obliczeń ML",
                    message = error
                )
                prediction == null -> StatusMessageCard(
                    title = "Brak danych",
                    message = "Wczytywanie danych historii cykli..."
                )
                else -> {
                    PredictionHeroCard(prediction = prediction, today = today)

                    if (prediction.futureForecasts.isNotEmpty()) {
                        FutureForecastsCard(
                            forecasts = prediction.futureForecasts,
                            bestModelName = prediction.bestModelName,
                            today = today
                        )
                    }

                    CycleStatisticsSection(
                        stats = prediction.cycleStatistics,
                        trainingCycles = prediction.trainingCycles,
                        trainSplitCycles = prediction.trainSplitCycles,
                        testCycles = prediction.testCycles,
                        hasTestSplit = prediction.hasTestSplit
                    )

                    CycleHistoryForecastCard(
                        historicalCycles = prediction.historicalCycles,
                        averageLength = prediction.cycleStatistics.averageCycleLength,
                        modelPredictions = prediction.modelPredictions,
                        bestModelName = prediction.bestModelName
                    )

                    ModelErrorComparisonCard(
                        modelPredictions = prediction.modelPredictions,
                        bestModelName = prediction.bestModelName,
                        baselineMae = prediction.baselineMae
                    )

                    ValidationComparisonCard(
                        validationPoints = prediction.validationPoints,
                        bestModelName = prediction.bestModelName
                    )

                    BbtChartCard(
                        bbtSeries = prediction.bbtSeries,
                        fromCurrentCycle = prediction.bbtFromCurrentCycle,
                        currentFeatures = prediction.currentFeatures,
                        bbtOvulationAssessment = prediction.bbtOvulationAssessment
                    )

                    if (prediction.modelPredictions.isNotEmpty()) {
                        DetailedModelsSection(
                            modelPredictions = prediction.modelPredictions,
                            bestModelName = prediction.bestModelName,
                            baselineMae = prediction.baselineMae
                        )
                    }

                    prediction.currentFeatures?.let { features ->
                        CurrentFeaturesCard(
                            features = features,
                            latestPeriodStart = prediction.latestPeriodStart
                        )
                    }
                }
            }

            DisclaimerCard()
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun LoadingCard() {
    Card(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(20.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            CircularProgressIndicator(modifier = Modifier.size(28.dp), strokeWidth = 3.dp)
            Column {
                Text("Trenowanie modeli ML...", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Obliczanie prognozy, walidacji i statystyk cykli.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

@Composable
private fun StatusMessageCard(title: String, message: String) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Text(message, style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
private fun PredictionHeroCard(
    prediction: CyclePredictionResult,
    today: LocalDate
) {
    val predictedDate = prediction.predictedPeriodDate
    val predictedLength = prediction.predictedCycleLength

    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.primaryContainer,
            contentColor = MaterialTheme.colorScheme.onPrimaryContainer
        )
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (predictedDate == null) {
                Text(
                    "Prognoza ML niedostępna",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    prediction.message,
                    style = MaterialTheme.typography.bodyMedium
                )
            } else {
                val daysUntil = ChronoUnit.DAYS.between(today, predictedDate).toInt()
                val countdownLabel = when {
                    daysUntil > 1 -> "Za $daysUntil dni"
                    daysUntil == 1 -> "Jutro"
                    daysUntil == 0 -> "Dziś"
                    daysUntil == -1 -> "1 dzień po terminie"
                    else -> "${abs(daysUntil)} dni po terminie"
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        "Szacowana następna miesiączka",
                        style = MaterialTheme.typography.labelLarge
                    )
                    Surface(
                        color = MaterialTheme.colorScheme.primary,
                        contentColor = MaterialTheme.colorScheme.onPrimary,
                        shape = RoundedCornerShape(999.dp)
                    ) {
                        Text(
                            countdownLabel,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }

                Text(
                    predictedDate.format(fullDateFormat),
                    style = MaterialTheme.typography.headlineLarge,
                    fontWeight = FontWeight.Bold
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    predictedLength?.let {
                        Text(
                            "Długość: ${fmt1(it)} dni",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium
                        )
                    }
                    prediction.bestModelName?.let {
                        Text(
                            "• Model: $it",
                            style = MaterialTheme.typography.bodyMedium
                        )
                    }
                }

                val currentDay = prediction.currentFeatures?.currentCycleDay
                    ?: prediction.latestPeriodStart?.let {
                        (ChronoUnit.DAYS.between(it, today) + 1).toInt().coerceAtLeast(1)
                    }

                if (currentDay != null && predictedLength != null && predictedLength > 0.0) {
                    val progress = (currentDay.toFloat() / predictedLength.toFloat()).coerceIn(0f, 1f)
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                "Postęp bieżącego cyklu",
                                style = MaterialTheme.typography.labelSmall
                            )
                            Text(
                                "Dzień $currentDay z ~${predictedLength.roundToInt()}",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                        LinearProgressIndicator(
                            progress = { progress },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(8.dp)
                                .clip(RoundedCornerShape(999.dp)),
                            color = MaterialTheme.colorScheme.primary,
                            trackColor = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.18f)
                        )
                    }
                }

                if (prediction.validationMae != null) {
                    val baselineDelta = prediction.baselineMae?.let { it - prediction.validationMae }
                    val maeText = buildString {
                        append("Błąd testowy (MAE): ±${fmt2(prediction.validationMae)} dni")
                        if (baselineDelta != null) {
                            val verb = if (baselineDelta >= 0) "lepiej" else "gorzej"
                            append(" (${fmt2(abs(baselineDelta))} d $verb od śr. hist.)")
                        }
                    }
                    Text(
                        maeText,
                        style = MaterialTheme.typography.bodySmall
                    )
                }

                val modeSummary = buildString {
                    append("Tryb: ${prediction.adaptationMode.label}")
                    if (prediction.adaptationMode == ModelAdaptationMode.FINE_TUNED) {
                        val pct = (prediction.personalizationWeight * 100.0).roundToInt()
                        append(" • ~$pct% lokalny")
                    }
                    if (prediction.globalDatasetSamples > 0) {
                        append(" (baza ${prediction.globalDatasetSamples} cykli)")
                    }
                }
                Text(
                    modeSummary,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Medium,
                    color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.9f)
                )

                Text(
                    prediction.message,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f)
                )
            }
        }
    }
}

@Composable
private fun FutureForecastsCard(
    forecasts: List<FutureCycleForecast>,
    bestModelName: String?,
    today: LocalDate
) {
    val monthHeaderFormat = remember { DateTimeFormatter.ofPattern("LLLL yyyy", polishLocale) }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    "Prognoza wielomiesięczna (łańcuchowa)",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Każdy kolejny cykl zakładany na podstawie poprzedniej prognozy (${bestModelName ?: "wybrany model"}, przesuwane okno t-3..t-1 bez przyszłych BBT).",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            HorizontalDivider()

            forecasts.forEach { item ->
                val daysUntil = ChronoUnit.DAYS.between(today, item.predictedStartDate).toInt()
                val statusText = when {
                    daysUntil > 1 -> "za $daysUntil d"
                    daysUntil == 1 -> "jutro"
                    daysUntil == 0 -> "dziś"
                    else -> "${abs(daysUntil)} d temu"
                }
                val monthName = item.predictedStartDate
                    .format(monthHeaderFormat)
                    .replaceFirstChar { it.titlecase(polishLocale) }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Surface(
                            color = if (item.stepIndex == 1) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.secondaryContainer,
                            contentColor = if (item.stepIndex == 1) MaterialTheme.colorScheme.onPrimary
                            else MaterialTheme.colorScheme.onSecondaryContainer,
                            shape = RoundedCornerShape(999.dp)
                        ) {
                            Text(
                                "#${item.stepIndex}",
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                        Column {
                            Text(
                                "${item.predictedStartDate.format(fullDateFormat)} – ${item.predictedEndDate.format(fullDateFormat)}",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = if (item.stepIndex == 1) FontWeight.SemiBold else FontWeight.Medium
                            )
                            Text(
                                "$monthName • $statusText",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                    Text(
                        "${fmt1(item.predictedCycleLength)} d",
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
            }
        }
    }
}

@Composable
private fun CycleStatisticsSection(
    stats: CycleStatistics,
    trainingCycles: Int,
    trainSplitCycles: Int,
    testCycles: Int,
    hasTestSplit: Boolean
) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Statystyki cykli", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)

        val regularityLabel = stats.stdDevCycleLength?.let { sd ->
            when {
                sd <= 2.0 -> "Bardzo regularny"
                sd <= 4.0 -> "Umiarkowany"
                else -> "Zmienny"
            }
        } ?: "Brak danych"

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            StatTile(
                modifier = Modifier.weight(1f),
                label = "Średni cykl",
                value = stats.averageCycleLength?.let { "${fmt1(it)} d" } ?: "—",
                subtext = "Z ${stats.completedCycles} cykli"
            )
            StatTile(
                modifier = Modifier.weight(1f),
                label = "Mediana",
                value = stats.medianCycleLength?.let { "${fmt1(it)} d" } ?: "—",
                subtext = "Wartość środkowa"
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            StatTile(
                modifier = Modifier.weight(1f),
                label = "Odchylenie (SD)",
                value = stats.stdDevCycleLength?.let { "±${fmt2(it)} d" } ?: "—",
                subtext = regularityLabel
            )
            StatTile(
                modifier = Modifier.weight(1f),
                label = "Zakres (Min–Max)",
                value = if (stats.minCycleLength != null && stats.maxCycleLength != null) {
                    "${stats.minCycleLength}–${stats.maxCycleLength} d"
                } else "—",
                subtext = if (stats.minCycleLength != null && stats.maxCycleLength != null) {
                    "Rozstęp: ${stats.maxCycleLength - stats.minCycleLength} d"
                } else "Brak danych"
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            StatTile(
                modifier = Modifier.weight(1f),
                label = "Śr. miesiączka",
                value = stats.averagePeriodDuration?.let { "${fmt1(it)} d" } ?: "—",
                subtext = "Czas krwawienia"
            )
            StatTile(
                modifier = Modifier.weight(1f),
                label = if (hasTestSplit) "Podział Train / Test" else "Zbiór danych ML",
                value = if (hasTestSplit) {
                    "$trainSplitCycles / $testCycles"
                } else {
                    "$trainingCycles / 0"
                },
                subtext = if (hasTestSplit) {
                    "80/20 + CV • ${stats.totalTemperatureCount} BBT"
                } else {
                    "Tren. / Test • ${stats.totalTemperatureCount} BBT"
                }
            )
        }
    }
}

@Composable
private fun StatTile(
    modifier: Modifier = Modifier,
    label: String,
    value: String,
    subtext: String
) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant
        )
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            Text(
                label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                value,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                subtext,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CycleHistoryForecastCard(
    historicalCycles: List<HistoricalCyclePoint>,
    averageLength: Double?,
    modelPredictions: List<ModelPrediction>,
    bestModelName: String?
) {
    val displayedHistory = remember(historicalCycles) { historicalCycles.takeLast(12) }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    "Historia długości cykli i prognoza",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Ostatnie ${displayedHistory.size} zakończonych cykli oraz prognozy 3 modeli (dni)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (displayedHistory.isEmpty() && modelPredictions.isEmpty()) {
                Text(
                    "Dodaj co najmniej dwie miesiączki, aby zobaczyć wykres długości cykli.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                CycleHistoryForecastChart(
                    history = displayedHistory,
                    averageLength = averageLength,
                    modelPredictions = modelPredictions,
                    bestModelName = bestModelName,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(220.dp)
                )

                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    LegendDot(color = MaterialTheme.colorScheme.primary, label = "Historia")
                    averageLength?.let {
                        LegendDot(
                            color = MaterialTheme.colorScheme.outline,
                            label = "Średnia (${fmt1(it)} d)"
                        )
                    }
                    modelPredictions.forEach { pred ->
                        val suffix = if (pred.modelName == bestModelName) " ★" else ""
                        LegendDot(
                            color = modelColor(pred.modelName),
                            label = "${shortModelName(pred.modelName)}: ${fmt1(pred.predictedCycleLength)} d$suffix"
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CycleHistoryForecastChart(
    history: List<HistoricalCyclePoint>,
    averageLength: Double?,
    modelPredictions: List<ModelPrediction>,
    bestModelName: String?,
    modifier: Modifier = Modifier
) {
    val textMeasurer = rememberTextMeasurer()
    val primaryColor = MaterialTheme.colorScheme.primary
    val onSurface = MaterialTheme.colorScheme.onSurface
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val avgColor = MaterialTheme.colorScheme.outline
    val labelStyle = TextStyle(
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontSize = 10.sp
    )

    val allValues = buildList {
        history.forEach { add(it.cycleLengthDays.toDouble()) }
        modelPredictions.forEach { add(it.predictedCycleLength) }
        averageLength?.let { add(it) }
    }
    if (allValues.isEmpty()) return

    val rawMin = allValues.min()
    val rawMax = allValues.max()
    val paddingY = max(2.0, (rawMax - rawMin) * 0.2)
    val yMin = floor(rawMin - paddingY)
    val yMax = ceil(rawMax + paddingY).coerceAtLeast(yMin + 4.0)

    val hasPredictionCol = modelPredictions.isNotEmpty()
    val totalSlots = history.size + if (hasPredictionCol) 1 else 0

    Canvas(modifier = modifier) {
        val leftPad = 36.dp.toPx()
        val rightPad = 14.dp.toPx()
        val topPad = 12.dp.toPx()
        val bottomPad = 26.dp.toPx()

        val chartW = (size.width - leftPad - rightPad).coerceAtLeast(1f)
        val chartH = (size.height - topPad - bottomPad).coerceAtLeast(1f)

        fun yFor(value: Double): Float {
            val norm = ((value - yMin) / (yMax - yMin)).toFloat().coerceIn(0f, 1f)
            return topPad + chartH * (1f - norm)
        }

        fun xFor(index: Int): Float {
            if (totalSlots <= 1) return leftPad + chartW / 2f
            return leftPad + chartW * (index.toFloat() / (totalSlots - 1).toFloat())
        }

        // Poziome linie siatki i etykiety osi Y
        val gridSteps = 4
        for (i in 0..gridSteps) {
            val v = yMin + (yMax - yMin) * (i.toDouble() / gridSteps)
            val y = yFor(v)
            drawLine(
                color = gridColor.copy(alpha = 0.55f),
                start = Offset(leftPad, y),
                end = Offset(size.width - rightPad, y),
                strokeWidth = 1.dp.toPx()
            )
            val text = v.roundToInt().toString()
            val measured = textMeasurer.measure(text, labelStyle)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(
                    x = (leftPad - measured.size.width - 6.dp.toPx()).coerceAtLeast(0f),
                    y = y - measured.size.height / 2f
                )
            )
        }

        // Linia średniej historycznej
        if (averageLength != null) {
            val avgY = yFor(averageLength)
            drawLine(
                color = avgColor.copy(alpha = 0.8f),
                start = Offset(leftPad, avgY),
                end = Offset(size.width - rightPad, avgY),
                strokeWidth = 1.5.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f), 0f)
            )
        }

        // Wykres linii historii z wypełnieniem gradientowym
        if (history.isNotEmpty()) {
            val points = history.mapIndexed { idx, item ->
                Offset(xFor(idx), yFor(item.cycleLengthDays.toDouble()))
            }

            if (points.size >= 2) {
                val fillPath = Path().apply {
                    moveTo(points.first().x, topPad + chartH)
                    points.forEach { lineTo(it.x, it.y) }
                    lineTo(points.last().x, topPad + chartH)
                    close()
                }
                drawPath(
                    path = fillPath,
                    brush = Brush.verticalGradient(
                        colors = listOf(
                            primaryColor.copy(alpha = 0.25f),
                            primaryColor.copy(alpha = 0.0f)
                        ),
                        startY = topPad,
                        endY = topPad + chartH
                    )
                )

                val linePath = Path().apply {
                    moveTo(points.first().x, points.first().y)
                    points.drop(1).forEach { lineTo(it.x, it.y) }
                }
                drawPath(
                    path = linePath,
                    color = primaryColor,
                    style = Stroke(
                        width = 2.5.dp.toPx(),
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round
                    )
                )
            }

            points.forEach { pt ->
                drawCircle(
                    color = primaryColor,
                    radius = 4.dp.toPx(),
                    center = pt
                )
                drawCircle(
                    color = onSurface,
                    radius = 1.5.dp.toPx(),
                    center = pt
                )
            }

            // Połączenie z kolumną prognozy
            if (hasPredictionCol) {
                val lastPt = points.last()
                val predX = xFor(history.size)

                // Pionowy separator strefy prognozy
                drawLine(
                    color = gridColor.copy(alpha = 0.7f),
                    start = Offset(predX, topPad),
                    end = Offset(predX, topPad + chartH),
                    strokeWidth = 1.dp.toPx(),
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f), 0f)
                )

                modelPredictions.forEach { pred ->
                    val predY = yFor(pred.predictedCycleLength)
                    val color = modelColor(pred.modelName)
                    val isBest = pred.modelName == bestModelName
                    drawLine(
                        color = color.copy(alpha = if (isBest) 0.95f else 0.55f),
                        start = lastPt,
                        end = Offset(predX, predY),
                        strokeWidth = if (isBest) 2.2.dp.toPx() else 1.4.dp.toPx(),
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f), 0f)
                    )
                }
            }
        }

        // Punkty prognoz modeli
        if (hasPredictionCol) {
            val predX = xFor(history.size)
            modelPredictions.forEach { pred ->
                val predY = yFor(pred.predictedCycleLength)
                val color = modelColor(pred.modelName)
                val isBest = pred.modelName == bestModelName
                if (isBest) {
                    drawCircle(
                        color = color.copy(alpha = 0.30f),
                        radius = 9.dp.toPx(),
                        center = Offset(predX, predY)
                    )
                }
                drawCircle(
                    color = color,
                    radius = if (isBest) 5.5.dp.toPx() else 4.2.dp.toPx(),
                    center = Offset(predX, predY)
                )
            }
        }

        // Etykiety osi X (z ograniczoną gęstością, żeby nie nachodziły na siebie)
        val xLabelStep = when {
            history.size <= 5 -> 1
            history.size <= 9 -> 2
            else -> 3
        }
        history.forEachIndexed { idx, item ->
            if (idx % xLabelStep == 0 || idx == history.lastIndex) {
                val label = item.cycleStart.format(monthYearShortFormat)
                val measured = textMeasurer.measure(label, labelStyle)
                val x = (xFor(idx) - measured.size.width / 2f)
                    .coerceIn(leftPad, size.width - rightPad - measured.size.width)
                drawText(
                    textLayoutResult = measured,
                    topLeft = Offset(x, topPad + chartH + 6.dp.toPx())
                )
            }
        }
        if (hasPredictionCol) {
            val measured = textMeasurer.measure(
                "Prog.",
                labelStyle.copy(color = primaryColor, fontWeight = FontWeight.Bold)
            )
            val x = (xFor(history.size) - measured.size.width / 2f)
                .coerceIn(leftPad, size.width - measured.size.width)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(x, topPad + chartH + 6.dp.toPx())
            )
        }
    }
}

@Composable
private fun ModelErrorComparisonCard(
    modelPredictions: List<ModelPrediction>,
    bestModelName: String?,
    baselineMae: Double?
) {
    val modelsWithMetrics = remember(modelPredictions) {
        modelPredictions.filter { it.mae != null }
    }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    "Porównanie błędów na zbiorze testowym (MAE i RMSE)",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Ocena modeli skalibrowanych przez CV na niezależnym zbiorze testowym 20% (dni)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (modelsWithMetrics.isEmpty()) {
                Text(
                    "Ocena na zbiorze testowym wymaga co najmniej 8 cykli treningowych.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                ModelErrorBarChart(
                    models = modelsWithMetrics,
                    bestModelName = bestModelName,
                    baselineMae = baselineMae,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(210.dp)
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LegendDot(color = MaterialTheme.colorScheme.primary, label = "MAE")
                    LegendDot(color = MaterialTheme.colorScheme.tertiary, label = "RMSE")
                    baselineMae?.let {
                        LegendDot(
                            color = ColorBaseline,
                            label = "Śr. hist. MAE (${fmt2(it)} d)"
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelErrorBarChart(
    models: List<ModelPrediction>,
    bestModelName: String?,
    baselineMae: Double?,
    modifier: Modifier = Modifier
) {
    val textMeasurer = rememberTextMeasurer()
    val maeBarColor = MaterialTheme.colorScheme.primary
    val rmseBarColor = MaterialTheme.colorScheme.tertiary
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val labelStyle = TextStyle(
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontSize = 10.sp
    )
    val valueStyle = TextStyle(
        color = MaterialTheme.colorScheme.onSurface,
        fontSize = 10.sp,
        fontWeight = FontWeight.Medium
    )

    val maxError = buildList {
        models.forEach { m ->
            m.mae?.let { add(it) }
            m.rmse?.let { add(it) }
        }
        baselineMae?.let { add(it) }
    }.maxOrNull()?.coerceAtLeast(0.5) ?: 1.0
    val yMax = maxError * 1.25

    Canvas(modifier = modifier) {
        val leftPad = 36.dp.toPx()
        val rightPad = 12.dp.toPx()
        val topPad = 18.dp.toPx()
        val bottomPad = 30.dp.toPx()

        val chartW = (size.width - leftPad - rightPad).coerceAtLeast(1f)
        val chartH = (size.height - topPad - bottomPad).coerceAtLeast(1f)

        fun yFor(value: Double): Float {
            val norm = (value / yMax).toFloat().coerceIn(0f, 1f)
            return topPad + chartH * (1f - norm)
        }

        // Siatka Y
        val steps = 4
        for (i in 0..steps) {
            val v = yMax * (i.toDouble() / steps)
            val y = yFor(v)
            drawLine(
                color = gridColor.copy(alpha = 0.5f),
                start = Offset(leftPad, y),
                end = Offset(size.width - rightPad, y),
                strokeWidth = 1.dp.toPx()
            )
            val measured = textMeasurer.measure(fmt1(v), labelStyle)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(
                    x = (leftPad - measured.size.width - 6.dp.toPx()).coerceAtLeast(0f),
                    y = y - measured.size.height / 2f
                )
            )
        }

        val groupWidth = chartW / models.size
        val barWidth = (groupWidth * 0.26f).coerceIn(14.dp.toPx(), 32.dp.toPx())
        val barGap = 6.dp.toPx()

        models.forEachIndexed { idx, model ->
            val groupCenter = leftPad + groupWidth * (idx + 0.5f)
            val mae = model.mae ?: 0.0
            val rmse = model.rmse ?: 0.0

            val maeLeft = groupCenter - barWidth - barGap / 2f
            val rmseLeft = groupCenter + barGap / 2f

            val maeTop = yFor(mae)
            val rmseTop = yFor(rmse)
            val baseLineY = topPad + chartH

            // Słupek MAE
            drawRoundRect(
                color = maeBarColor,
                topLeft = Offset(maeLeft, maeTop),
                size = Size(barWidth, (baseLineY - maeTop).coerceAtLeast(2f)),
                cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx())
            )
            val maeMeasured = textMeasurer.measure(fmt2(mae), valueStyle)
            drawText(
                textLayoutResult = maeMeasured,
                topLeft = Offset(
                    x = maeLeft + barWidth / 2f - maeMeasured.size.width / 2f,
                    y = (maeTop - maeMeasured.size.height - 3.dp.toPx()).coerceAtLeast(0f)
                )
            )

            // Słupek RMSE
            drawRoundRect(
                color = rmseBarColor,
                topLeft = Offset(rmseLeft, rmseTop),
                size = Size(barWidth, (baseLineY - rmseTop).coerceAtLeast(2f)),
                cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx())
            )
            val rmseMeasured = textMeasurer.measure(fmt2(rmse), valueStyle)
            drawText(
                textLayoutResult = rmseMeasured,
                topLeft = Offset(
                    x = rmseLeft + barWidth / 2f - rmseMeasured.size.width / 2f,
                    y = (rmseTop - rmseMeasured.size.height - 3.dp.toPx()).coerceAtLeast(0f)
                )
            )

            // Nazwa modelu
            val isBest = model.modelName == bestModelName
            val name = shortModelName(model.modelName) + if (isBest) " ★" else ""
            val nameMeasured = textMeasurer.measure(
                name,
                labelStyle.copy(
                    color = if (isBest) maeBarColor else labelStyle.color,
                    fontWeight = if (isBest) FontWeight.Bold else FontWeight.Normal
                )
            )
            drawText(
                textLayoutResult = nameMeasured,
                topLeft = Offset(
                    x = groupCenter - nameMeasured.size.width / 2f,
                    y = baseLineY + 8.dp.toPx()
                )
            )
        }

        // Linia odniesienia Baseline MAE
        if (baselineMae != null) {
            val baseY = yFor(baselineMae)
            drawLine(
                color = ColorBaseline,
                start = Offset(leftPad, baseY),
                end = Offset(size.width - rightPad, baseY),
                strokeWidth = 2.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 8f), 0f)
            )
        }
    }
}

private enum class ValidationFilter(val label: String) {
    ALL("Wszystkie"),
    LINEAR("Regresja"),
    FOREST("Forest"),
    BOOSTING("Boosting"),
    BASELINE("Śr. hist.")
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ValidationComparisonCard(
    validationPoints: List<ValidationCyclePoint>,
    bestModelName: String?
) {
    var selectedFilter by remember { mutableStateOf(ValidationFilter.ALL) }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    "Zbiór testowy: rzeczywiste vs prognozowane",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Porównanie przewidywań modeli (trenowanych na 80% + CV) na niezależnym zbiorze testowym (20%)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (validationPoints.isEmpty()) {
                Text(
                    "Brak punktów testowych. Do podziału chronologicznego 80/20 + CV potrzeba co najmniej 8 cykli treningowych.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    ValidationFilter.entries.forEach { filter ->
                        FilterChip(
                            selected = selectedFilter == filter,
                            onClick = { selectedFilter = filter },
                            label = { Text(filter.label, style = MaterialTheme.typography.labelSmall) }
                        )
                    }
                }

                ValidationLineChart(
                    points = validationPoints,
                    filter = selectedFilter,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(200.dp)
                )

                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    LegendDot(color = MaterialTheme.colorScheme.primary, label = "Rzeczywista")
                    if (selectedFilter == ValidationFilter.ALL || selectedFilter == ValidationFilter.LINEAR) {
                        LegendDot(color = ColorLinear, label = "Regresja")
                    }
                    if (selectedFilter == ValidationFilter.ALL || selectedFilter == ValidationFilter.FOREST) {
                        LegendDot(color = ColorForest, label = "Forest")
                    }
                    if (selectedFilter == ValidationFilter.ALL || selectedFilter == ValidationFilter.BOOSTING) {
                        LegendDot(color = ColorBoosting, label = "Boosting")
                    }
                    if (selectedFilter == ValidationFilter.ALL || selectedFilter == ValidationFilter.BASELINE) {
                        LegendDot(color = ColorBaseline, label = "Śr. hist.")
                    }
                }

                HorizontalDivider()

                val focusLabel = when (selectedFilter) {
                    ValidationFilter.LINEAR -> ModelTrainer.LINEAR
                    ValidationFilter.FOREST -> ModelTrainer.FOREST
                    ValidationFilter.BOOSTING -> ModelTrainer.BOOSTING
                    ValidationFilter.BASELINE -> "Śr. historyczna"
                    ValidationFilter.ALL -> bestModelName ?: ModelTrainer.LINEAR
                }

                Text(
                    "Błędy na zbiorze testowym ($focusLabel):",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Medium
                )

                validationPoints.forEach { pt ->
                    val predVal = when (selectedFilter) {
                        ValidationFilter.LINEAR -> pt.linearPredicted
                        ValidationFilter.FOREST -> pt.forestPredicted
                        ValidationFilter.BOOSTING -> pt.boostingPredicted
                        ValidationFilter.BASELINE -> pt.baselinePredicted
                        ValidationFilter.ALL -> when (bestModelName) {
                            ModelTrainer.FOREST -> pt.forestPredicted
                            ModelTrainer.BOOSTING -> pt.boostingPredicted
                            else -> pt.linearPredicted
                        }
                    }
                    val err = predVal - pt.actualCycleLength
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            pt.cycleStart.format(fullDateFormat),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            "Rzecz.: ${fmt1(pt.actualCycleLength)} d  •  Prog.: ${fmt1(predVal)} d",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            "${fmtSigned1(err)} d",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = if (abs(err) <= 1.5) ColorForest else ColorBoosting
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ValidationLineChart(
    points: List<ValidationCyclePoint>,
    filter: ValidationFilter,
    modifier: Modifier = Modifier
) {
    val textMeasurer = rememberTextMeasurer()
    val actualColor = MaterialTheme.colorScheme.primary
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val labelStyle = TextStyle(
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontSize = 10.sp
    )

    val series = buildList {
        if (filter == ValidationFilter.ALL || filter == ValidationFilter.LINEAR) {
            add(ColorLinear to points.map { it.linearPredicted })
        }
        if (filter == ValidationFilter.ALL || filter == ValidationFilter.FOREST) {
            add(ColorForest to points.map { it.forestPredicted })
        }
        if (filter == ValidationFilter.ALL || filter == ValidationFilter.BOOSTING) {
            add(ColorBoosting to points.map { it.boostingPredicted })
        }
        if (filter == ValidationFilter.ALL || filter == ValidationFilter.BASELINE) {
            add(ColorBaseline to points.map { it.baselinePredicted })
        }
    }

    val allValues = buildList {
        points.forEach { add(it.actualCycleLength) }
        series.forEach { (_, vals) -> addAll(vals) }
    }
    if (allValues.isEmpty()) return

    val rawMin = allValues.min()
    val rawMax = allValues.max()
    val padY = max(1.5, (rawMax - rawMin) * 0.25)
    val yMin = floor(rawMin - padY)
    val yMax = ceil(rawMax + padY).coerceAtLeast(yMin + 3.0)

    Canvas(modifier = modifier) {
        val leftPad = 36.dp.toPx()
        val rightPad = 16.dp.toPx()
        val topPad = 12.dp.toPx()
        val bottomPad = 26.dp.toPx()

        val chartW = (size.width - leftPad - rightPad).coerceAtLeast(1f)
        val chartH = (size.height - topPad - bottomPad).coerceAtLeast(1f)

        fun yFor(value: Double): Float {
            val norm = ((value - yMin) / (yMax - yMin)).toFloat().coerceIn(0f, 1f)
            return topPad + chartH * (1f - norm)
        }

        fun xFor(index: Int): Float {
            if (points.size <= 1) return leftPad + chartW / 2f
            return leftPad + chartW * (index.toFloat() / (points.size - 1).toFloat())
        }

        val gridSteps = 4
        for (i in 0..gridSteps) {
            val v = yMin + (yMax - yMin) * (i.toDouble() / gridSteps)
            val y = yFor(v)
            drawLine(
                color = gridColor.copy(alpha = 0.5f),
                start = Offset(leftPad, y),
                end = Offset(size.width - rightPad, y),
                strokeWidth = 1.dp.toPx()
            )
            val measured = textMeasurer.measure(fmt1(v), labelStyle)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(
                    x = (leftPad - measured.size.width - 6.dp.toPx()).coerceAtLeast(0f),
                    y = y - measured.size.height / 2f
                )
            )
        }

        // Serie modeli (przerywane / cieńsze)
        series.forEach { (color, values) ->
            val offsets = values.mapIndexed { idx, v -> Offset(xFor(idx), yFor(v)) }
            if (offsets.size >= 2) {
                val path = Path().apply {
                    moveTo(offsets.first().x, offsets.first().y)
                    offsets.drop(1).forEach { lineTo(it.x, it.y) }
                }
                drawPath(
                    path = path,
                    color = color,
                    style = Stroke(
                        width = 2.dp.toPx(),
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 6f), 0f)
                    )
                )
            }
            offsets.forEach { pt ->
                drawCircle(color = color, radius = 4.dp.toPx(), center = pt)
            }
        }

        // Linia rzeczywista (wyraźna, ciągła)
        val actualOffsets = points.mapIndexed { idx, pt ->
            Offset(xFor(idx), yFor(pt.actualCycleLength))
        }
        if (actualOffsets.size >= 2) {
            val path = Path().apply {
                moveTo(actualOffsets.first().x, actualOffsets.first().y)
                actualOffsets.drop(1).forEach { lineTo(it.x, it.y) }
            }
            drawPath(
                path = path,
                color = actualColor,
                style = Stroke(
                    width = 3.dp.toPx(),
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round
                )
            )
        }
        actualOffsets.forEach { pt ->
            drawCircle(color = actualColor, radius = 5.dp.toPx(), center = pt)
        }

        // Etykiety osi X
        points.forEachIndexed { idx, pt ->
            val label = pt.cycleStart.format(monthYearShortFormat)
            val measured = textMeasurer.measure(label, labelStyle)
            val x = (xFor(idx) - measured.size.width / 2f)
                .coerceIn(leftPad, size.width - rightPad - measured.size.width)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(x, topPad + chartH + 6.dp.toPx())
            )
        }
    }
}

@Composable
private fun BbtChartCard(
    bbtSeries: List<DailyBbtPoint>,
    fromCurrentCycle: Boolean,
    currentFeatures: CurrentFeaturesSummary?,
    bbtOvulationAssessment: BbtOvulationAssessment?
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    if (fromCurrentCycle) "Temperatura BBT – bieżący cykl"
                    else "Temperatura BBT – ostatnie pomiary",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Wzrost temperatury (Δ BBT) po owulacji stanowi cechę wejściową dla modeli ML",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (bbtSeries.isEmpty()) {
                Text(
                    "Brak pomiarów temperatury BBT. Dodaj poranne pomiary, aby modele uwzględniały skok temperatury.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                BbtLineChart(
                    points = bbtSeries,
                    baselineTemp = currentFeatures?.baselineTemperature,
                    useCycleDayLabels = fromCurrentCycle,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(190.dp)
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    LegendDot(color = ColorBbt, label = "Pomiary BBT (°C)")
                    currentFeatures?.baselineTemperature?.let {
                        LegendDot(
                            color = ColorLinear,
                            label = "Baza dni 1–7 (${fmt2(it)} °C)"
                        )
                    }
                }

                if (currentFeatures != null) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            "Ostatnie 3 dni: ${currentFeatures.recentTemperature?.let { "${fmt2(it)} °C" } ?: "brak"}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            "Δ BBT: ${currentFeatures.temperatureDelta?.let { "${fmtSigned2(it)} °C" } ?: "brak"}",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = when {
                                currentFeatures.temperatureDelta == null -> MaterialTheme.colorScheme.onSurfaceVariant
                                currentFeatures.temperatureDelta >= 0.2 -> ColorBbt
                                else -> MaterialTheme.colorScheme.onSurface
                            }
                        )
                    }
                }

                if (bbtOvulationAssessment != null) {
                    val probPct = (bbtOvulationAssessment.postOvulationProbability * 100.0).roundToInt()
                    val phaseLabel = if (bbtOvulationAssessment.isPostOvulation) {
                        "Prawdopodobna faza poowulacyjna ($probPct%)"
                    } else {
                        "Faza przedowulacyjna / brak wyraźnego skoku ($probPct%)"
                    }
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f)
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Text(
                                "Detektor fazy BBT (model globalny)",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Text(
                                phaseLabel,
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                "Średnia faza lutealna w populacji: ~${fmt1(bbtOvulationAssessment.estimatedLutealPhaseDays)} dni (wskaźnik pomocniczy).",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun BbtLineChart(
    points: List<DailyBbtPoint>,
    baselineTemp: Double?,
    useCycleDayLabels: Boolean,
    modifier: Modifier = Modifier
) {
    val textMeasurer = rememberTextMeasurer()
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val labelStyle = TextStyle(
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontSize = 10.sp
    )

    val allTemps = buildList {
        points.forEach { add(it.temperatureCelsius) }
        baselineTemp?.let { add(it) }
    }
    val rawMin = allTemps.min()
    val rawMax = allTemps.max()
    val padY = max(0.15, (rawMax - rawMin) * 0.25)
    val yMin = (rawMin - padY)
    val yMax = (rawMax + padY).coerceAtLeast(yMin + 0.4)

    Canvas(modifier = modifier) {
        val leftPad = 42.dp.toPx()
        val rightPad = 12.dp.toPx()
        val topPad = 12.dp.toPx()
        val bottomPad = 26.dp.toPx()

        val chartW = (size.width - leftPad - rightPad).coerceAtLeast(1f)
        val chartH = (size.height - topPad - bottomPad).coerceAtLeast(1f)

        fun yFor(temp: Double): Float {
            val norm = ((temp - yMin) / (yMax - yMin)).toFloat().coerceIn(0f, 1f)
            return topPad + chartH * (1f - norm)
        }

        fun xFor(index: Int): Float {
            if (points.size <= 1) return leftPad + chartW / 2f
            return leftPad + chartW * (index.toFloat() / (points.size - 1).toFloat())
        }

        val steps = 4
        for (i in 0..steps) {
            val v = yMin + (yMax - yMin) * (i.toDouble() / steps)
            val y = yFor(v)
            drawLine(
                color = gridColor.copy(alpha = 0.5f),
                start = Offset(leftPad, y),
                end = Offset(size.width - rightPad, y),
                strokeWidth = 1.dp.toPx()
            )
            val measured = textMeasurer.measure(fmt2(v), labelStyle)
            drawText(
                textLayoutResult = measured,
                topLeft = Offset(
                    x = (leftPad - measured.size.width - 5.dp.toPx()).coerceAtLeast(0f),
                    y = y - measured.size.height / 2f
                )
            )
        }

        if (baselineTemp != null) {
            val baseY = yFor(baselineTemp)
            drawLine(
                color = ColorLinear.copy(alpha = 0.9f),
                start = Offset(leftPad, baseY),
                end = Offset(size.width - rightPad, baseY),
                strokeWidth = 1.6.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 6f), 0f)
            )
        }

        val offsets = points.mapIndexed { idx, pt ->
            Offset(xFor(idx), yFor(pt.temperatureCelsius))
        }
        if (offsets.size >= 2) {
            val fillPath = Path().apply {
                moveTo(offsets.first().x, topPad + chartH)
                offsets.forEach { lineTo(it.x, it.y) }
                lineTo(offsets.last().x, topPad + chartH)
                close()
            }
            drawPath(
                path = fillPath,
                brush = Brush.verticalGradient(
                    colors = listOf(
                        ColorBbt.copy(alpha = 0.25f),
                        ColorBbt.copy(alpha = 0.0f)
                    ),
                    startY = topPad,
                    endY = topPad + chartH
                )
            )

            val linePath = Path().apply {
                moveTo(offsets.first().x, offsets.first().y)
                offsets.drop(1).forEach { lineTo(it.x, it.y) }
            }
            drawPath(
                path = linePath,
                color = ColorBbt,
                style = Stroke(
                    width = 2.4.dp.toPx(),
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round
                )
            )
        }

        offsets.forEach { pt ->
            drawCircle(color = ColorBbt, radius = 3.5.dp.toPx(), center = pt)
        }

        val labelStep = max(1, ceil(points.size / 5.0).toInt())
        points.forEachIndexed { idx, pt ->
            if (idx % labelStep == 0 || idx == points.lastIndex) {
                val label = if (useCycleDayLabels && pt.cycleDay != null) {
                    "D${pt.cycleDay}"
                } else {
                    pt.date.format(shortDateFormat)
                }
                val measured = textMeasurer.measure(label, labelStyle)
                val x = (xFor(idx) - measured.size.width / 2f)
                    .coerceIn(leftPad, size.width - rightPad - measured.size.width)
                drawText(
                    textLayoutResult = measured,
                    topLeft = Offset(x, topPad + chartH + 6.dp.toPx())
                )
            }
        }
    }
}

@Composable
private fun DetailedModelsSection(
    modelPredictions: List<ModelPrediction>,
    bestModelName: String?,
    baselineMae: Double?
) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(
            "Szczegóły 3 modeli ML",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold
        )
        modelPredictions.forEach { model ->
            val isBest = model.modelName == bestModelName
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(
                    containerColor = if (isBest) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceVariant,
                    contentColor = if (isBest) MaterialTheme.colorScheme.onPrimaryContainer
                    else MaterialTheme.colorScheme.onSurfaceVariant
                ),
                border = if (isBest) {
                    BorderStroke(1.2.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.6f))
                } else null
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(10.dp)
                                    .clip(CircleShape)
                                    .background(modelColor(model.modelName))
                            )
                            Text(
                                model.modelName,
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold
                            )
                        }
                        if (isBest) {
                            Surface(
                                color = MaterialTheme.colorScheme.primary,
                                contentColor = MaterialTheme.colorScheme.onPrimary,
                                shape = RoundedCornerShape(999.dp)
                            ) {
                                Text(
                                    "Wybrany (CV)",
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.SemiBold
                                )
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            "Data: ${model.predictedPeriodDate.format(fullDateFormat)}",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium
                        )
                        Text(
                            "Cykl: ${fmt2(model.predictedCycleLength)} dni",
                            style = MaterialTheme.typography.bodyMedium
                        )
                    }

                    HorizontalDivider(
                        color = (if (isBest) MaterialTheme.colorScheme.onPrimaryContainer
                        else MaterialTheme.colorScheme.onSurfaceVariant).copy(alpha = 0.16f)
                    )

                    if (model.mae != null) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            MetricMini("Test MAE", "${fmt2(model.mae)} d")
                            MetricMini("Test RMSE", model.rmse?.let { "${fmt2(it)} d" } ?: "—")
                            MetricMini("Test R²", model.r2?.let { fmt2(it) } ?: "n/d")
                        }
                        if (baselineMae != null) {
                            val diff = baselineMae - model.mae
                            val desc = if (diff >= 0) {
                                "Lepszy od średniej historycznej o ${fmt2(diff)} d"
                            } else {
                                "Gorszy od średniej historycznej o ${fmt2(abs(diff))} d"
                            }
                            Text(desc, style = MaterialTheme.typography.labelSmall)
                        }
                    } else {
                        Text(
                            "Brak metryk testowych (wymagane min. 8 cykli treningowych).",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }

                    if (model.hyperparametersSummary.isNotBlank()) {
                        HorizontalDivider(
                            color = (if (isBest) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onSurfaceVariant).copy(alpha = 0.16f)
                        )
                        Text(
                            "Hiperparametry: ${model.hyperparametersSummary}",
                            style = MaterialTheme.typography.labelSmall
                        )
                        val calibrationInfo = if (model.wasCalibrated && model.tuningCvMae != null) {
                            "Kalibracja i wybór (CV): ${model.testedCombinations} konf., ${model.cvFolds} kroków (CV MAE: ${fmt2(model.tuningCvMae)} d)"
                        } else {
                            "Użyto hiperparametrów domyślnych (za mało danych na CV)"
                        }
                        Text(
                            calibrationInfo,
                            style = MaterialTheme.typography.labelSmall,
                            color = (if (isBest) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onSurfaceVariant).copy(alpha = 0.8f)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MetricMini(label: String, value: String) {
    Column(horizontalAlignment = Alignment.Start) {
        Text(label, style = MaterialTheme.typography.labelSmall)
        Text(value, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun CurrentFeaturesCard(
    features: CurrentFeaturesSummary,
    latestPeriodStart: LocalDate?
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                "Cechy wejściowe bieżącej predykcji",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold
            )
            Text(
                "Parametry przekazane do wektora cech modeli ML dla aktualnego cyklu:",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            HorizontalDivider()

            latestPeriodStart?.let {
                FeatureRow("Początek bieżącego cyklu", it.format(fullDateFormat))
            }
            FeatureRow("Aktualny dzień cyklu", "Dzień ${features.currentCycleDay}")
            if (features.previousThreeLengths.size == 3) {
                FeatureRow(
                    "Poprzednie 3 cykle (t-3, t-2, t-1)",
                    "${features.previousThreeLengths[0]} d, ${features.previousThreeLengths[1]} d, ${features.previousThreeLengths[2]} d"
                )
            }
            FeatureRow(
                "Średnia BBT bazowa (dni 1–7)",
                features.baselineTemperature?.let { "${fmt2(it)} °C" } ?: "brak (min. 2 pomiary)"
            )
            FeatureRow(
                "Średnia BBT z ostatnich 3 dni",
                features.recentTemperature?.let { "${fmt2(it)} °C" } ?: "brak (min. 2 pomiary)"
            )
            FeatureRow(
                "Różnica temperatury (Δ BBT)",
                features.temperatureDelta?.let { "${fmtSigned2(it)} °C" } ?: "brak"
            )
        }
    }
}

@Composable
private fun FeatureRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f)
        )
        Spacer(Modifier.width(8.dp))
        Text(
            value,
            style = MaterialTheme.typography.bodySmall,
            fontWeight = FontWeight.SemiBold,
            textAlign = TextAlign.End
        )
    }
}

@Composable
private fun LegendDot(color: Color, label: String) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Box(
            modifier = Modifier
                .size(9.dp)
                .clip(CircleShape)
                .background(color)
        )
        Text(
            label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

@Composable
private fun DisclaimerCard() {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f)
    ) {
        Text(
            "Prognoza eksperymentalna — nie służy do diagnostyki medycznej ani antykoncepcji.",
            modifier = Modifier.padding(12.dp),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center
        )
    }
}

@Preview(showBackground = true, heightDp = 1600)
@Composable
private fun PredictionScreenPreview() {
    val sampleToday = LocalDate.of(2026, 11, 24)
    val sampleResult = CyclePredictionResult(
        predictedCycleLength = 29.4,
        predictedPeriodDate = LocalDate.of(2026, 12, 9),
        latestPeriodStart = LocalDate.of(2026, 11, 10),
        trainingCycles = 11,
        validationMae = 0.85,
        baselineMae = 1.42,
        message = "Prognoza została obliczona.",
        bestModelName = ModelTrainer.FOREST,
        trainSplitCycles = 8,
        testCycles = 3,
        hasTestSplit = true,
        modelPredictions = listOf(
            ModelPrediction(
                modelName = ModelTrainer.LINEAR,
                predictedCycleLength = 29.1,
                predictedPeriodDate = LocalDate.of(2026, 12, 9),
                mae = 1.12,
                rmse = 1.38,
                r2 = 0.42,
                hyperparametersSummary = "lr=0,01, reg=0,001, epoki=30",
                tuningCvMae = 1.04,
                testedCombinations = 27,
                cvFolds = 5,
                wasCalibrated = true
            ),
            ModelPrediction(
                modelName = ModelTrainer.FOREST,
                predictedCycleLength = 29.4,
                predictedPeriodDate = LocalDate.of(2026, 12, 9),
                mae = 0.85,
                rmse = 1.05,
                r2 = 0.67,
                hyperparametersSummary = "drzewa=50, głęb.=3, minLiść=2",
                tuningCvMae = 0.89,
                testedCombinations = 18,
                cvFolds = 5,
                wasCalibrated = true
            ),
            ModelPrediction(
                modelName = ModelTrainer.BOOSTING,
                predictedCycleLength = 28.8,
                predictedPeriodDate = LocalDate.of(2026, 12, 9),
                mae = 0.96,
                rmse = 1.18,
                r2 = 0.58,
                hyperparametersSummary = "drzewa=50, lr=0,05, głęb.=2, minLiść=2",
                tuningCvMae = 0.92,
                testedCombinations = 27,
                cvFolds = 5,
                wasCalibrated = true
            )
        ),
        historicalCycles = listOf(
            HistoricalCyclePoint(LocalDate.of(2026, 3, 28), 30, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 4, 27), 29, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 5, 26), 30, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 6, 25), 29, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 7, 24), 30, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 8, 23), 29, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 9, 21), 30, 5),
            HistoricalCyclePoint(LocalDate.of(2026, 10, 21), 28, 5)
        ),
        validationPoints = listOf(
            ValidationCyclePoint(LocalDate.of(2026, 8, 23), 29.0, 29.7, 29.3, 29.5, 29.7),
            ValidationCyclePoint(LocalDate.of(2026, 9, 21), 30.0, 29.2, 29.6, 29.4, 29.3),
            ValidationCyclePoint(LocalDate.of(2026, 10, 21), 28.0, 29.4, 28.9, 29.1, 29.7)
        ),
        cycleStatistics = CycleStatistics(
            completedCycles = 8,
            averageCycleLength = 29.38,
            medianCycleLength = 29.5,
            stdDevCycleLength = 0.70,
            minCycleLength = 28,
            maxCycleLength = 30,
            averagePeriodDuration = 5.0,
            totalTemperatureCount = 22
        ),
        currentFeatures = CurrentFeaturesSummary(
            currentCycleDay = 15,
            previousThreeLengths = listOf(29, 30, 28),
            baselineTemperature = 36.41,
            recentTemperature = 36.71,
            temperatureDelta = 0.30
        ),
        bbtSeries = listOf(
            DailyBbtPoint(LocalDate.of(2026, 11, 10), 1, 36.49),
            DailyBbtPoint(LocalDate.of(2026, 11, 11), 2, 36.42),
            DailyBbtPoint(LocalDate.of(2026, 11, 12), 3, 36.39),
            DailyBbtPoint(LocalDate.of(2026, 11, 13), 4, 36.44),
            DailyBbtPoint(LocalDate.of(2026, 11, 14), 5, 36.41),
            DailyBbtPoint(LocalDate.of(2026, 11, 16), 7, 36.40),
            DailyBbtPoint(LocalDate.of(2026, 11, 19), 10, 36.43),
            DailyBbtPoint(LocalDate.of(2026, 11, 21), 12, 36.58),
            DailyBbtPoint(LocalDate.of(2026, 11, 22), 13, 36.69),
            DailyBbtPoint(LocalDate.of(2026, 11, 23), 14, 36.73),
            DailyBbtPoint(LocalDate.of(2026, 11, 24), 15, 36.71)
        ),
        bbtFromCurrentCycle = true,
        adaptationMode = ModelAdaptationMode.FINE_TUNED,
        personalizationWeight = 11.0 / 17.0,
        globalDatasetSamples = 1203,
        bbtOvulationAssessment = BbtOvulationAssessment(
            postOvulationProbability = 0.78,
            isPostOvulation = true,
            threshold = 0.4,
            estimatedLutealPhaseDays = 13.14
        ),
        futureForecasts = listOf(
            FutureCycleForecast(
                stepIndex = 1,
                cycleStart = LocalDate.of(2026, 11, 10),
                predictedStartDate = LocalDate.of(2026, 12, 9),
                predictedEndDate = LocalDate.of(2026, 12, 13),
                predictedCycleLength = 29.4
            ),
            FutureCycleForecast(
                stepIndex = 2,
                cycleStart = LocalDate.of(2026, 12, 9),
                predictedStartDate = LocalDate.of(2027, 1, 7),
                predictedEndDate = LocalDate.of(2027, 1, 11),
                predictedCycleLength = 29.1
            ),
            FutureCycleForecast(
                stepIndex = 3,
                cycleStart = LocalDate.of(2027, 1, 7),
                predictedStartDate = LocalDate.of(2027, 2, 5),
                predictedEndDate = LocalDate.of(2027, 2, 9),
                predictedCycleLength = 29.2
            )
        )
    )

    CycleTrackerTheme(darkTheme = true) {
        PredictionScreen(
            prediction = sampleResult,
            loading = false,
            error = null,
            onBack = {},
            onRefresh = {},
            today = sampleToday
        )
    }
}

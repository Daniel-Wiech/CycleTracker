package com.wat.cycletracker

import android.app.DatePickerDialog
import android.app.TimePickerDialog
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.PermissionController
import androidx.health.connect.client.permission.HealthPermission
import androidx.health.connect.client.records.BasalBodyTemperatureRecord
import androidx.health.connect.client.request.ReadRecordsRequest
import androidx.health.connect.client.time.TimeRangeFilter
import com.wat.cycletracker.data.DatabaseProvider
import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import com.wat.cycletracker.data.TestDataImporter
import com.wat.cycletracker.ml.CyclePredictionRepository
import com.wat.cycletracker.ml.CyclePredictionResult
import com.wat.cycletracker.ml.ModelPrediction
import com.wat.cycletracker.ui.theme.CycleTrackerTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.YearMonth
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale

private val polish = Locale.forLanguageTag("pl-PL")
private val dateFormat = DateTimeFormatter.ofPattern("dd.MM.yyyy")
private val dateTimeFormat = DateTimeFormatter.ofPattern("dd.MM.yyyy HH:mm")
private val timeFormat = DateTimeFormatter.ofPattern("HH:mm")
private val monthFormat = DateTimeFormatter.ofPattern("LLLL yyyy", polish)

private fun LocalDate.asMillis(): Long =
    atStartOfDay(ZoneId.systemDefault()).toInstant().toEpochMilli()

private fun Long.asDate(): LocalDate =
    Instant.ofEpochMilli(this).atZone(ZoneId.systemDefault()).toLocalDate()

private fun number(value: Double): String = String.format(polish, "%.2f", value)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            CycleTrackerTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    CycleTrackerScreen(modifier = Modifier.padding(innerPadding))
                }
            }
        }
    }
}

@Composable
fun CycleTrackerScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val database = remember(context) { DatabaseProvider.getDatabase(context) }
    val periodDao = remember(database) { database.periodDao() }
    val temperatureDao = remember(database) { database.temperatureDao() }
    val repository = remember(context) { CyclePredictionRepository(context) }

    var periods by remember { mutableStateOf<List<PeriodEntry>>(emptyList()) }
    var temperatures by remember { mutableStateOf<List<TemperatureEntry>>(emptyList()) }
    var dataLoaded by remember { mutableStateOf(false) }
    var prediction by remember { mutableStateOf<CyclePredictionResult?>(null) }
    var predictionLoading by remember { mutableStateOf(false) }
    var predictionError by remember { mutableStateOf<String?>(null) }
    var importMessage by remember { mutableStateOf("") }
    var importing by remember { mutableStateOf(false) }

    // Początkowo pokazujemy po 4 najnowsze wpisy.
    var visiblePeriodCount by remember { mutableIntStateOf(4) }
    var visibleTemperatureCount by remember { mutableIntStateOf(4) }

    var month by remember { mutableStateOf(YearMonth.now()) }
    var periodStart by remember { mutableStateOf<LocalDate?>(null) }
    var periodEnd by remember { mutableStateOf<LocalDate?>(null) }
    var periodNotes by remember { mutableStateOf("") }
    var periodMessage by remember { mutableStateOf("") }

    var temperatureInput by remember { mutableStateOf("") }
    var temperatureDate by remember { mutableStateOf(LocalDate.now()) }
    var temperatureTime by remember {
        mutableStateOf(LocalTime.now().withSecond(0).withNano(0))
    }
    var temperatureMessage by remember { mutableStateOf("") }
    var healthText by remember { mutableStateOf("Nie pobrano jeszcze temperatury.") }

    val healthAvailable = remember(context) {
        HealthConnectClient.getSdkStatus(context) == HealthConnectClient.SDK_AVAILABLE
    }
    val healthClient = remember(context, healthAvailable) {
        if (healthAvailable) HealthConnectClient.getOrCreate(context) else null
    }
    val permissions = remember {
        setOf(HealthPermission.getReadPermission(BasalBodyTemperatureRecord::class))
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        contract = PermissionController.createRequestPermissionResultContract()
    ) { granted ->
        if (granted.containsAll(permissions)) {
            scope.launch {
                val client = healthClient
                healthText = if (client == null) "Health Connect jest niedostępny."
                else readTemperatureFromHealthConnect(client)
            }
        } else {
            healthText = "Odmówiono dostępu do Health Connect."
        }
    }

    LaunchedEffect(periodDao, temperatureDao) {
        try {
            periods = periodDao.getAll()
            temperatures = temperatureDao.getAll()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            periodMessage = "Błąd wczytywania danych: ${e.localizedMessage}"
        } finally {
            dataLoaded = true
        }
    }

    // Nowe dane w Room = nowe obliczenie prognozy.
    // Anulowanie starszej korutyny nie jest pokazywane jako błąd.
    LaunchedEffect(dataLoaded, periods, temperatures, repository) {
        if (!dataLoaded) return@LaunchedEffect
        predictionLoading = true
        predictionError = null
        try {
            prediction = repository.getPrediction()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            predictionError = "Błąd ML: ${e.localizedMessage}"
        } finally {
            predictionLoading = false
        }
    }

    Column(
        modifier = modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("CycleTracker", style = MaterialTheme.typography.headlineMedium)
        Spacer(Modifier.height(20.dp))

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text("Dane demonstracyjne", style = MaterialTheme.typography.titleMedium)
                Text("Importuje fikcyjne miesiączki i temperatury BBT do testowania modeli.")
                Button(
                    enabled = dataLoaded && !importing,
                    modifier = Modifier.fillMaxWidth(),
                    onClick = {
                        scope.launch {
                            importing = true
                            importMessage = ""
                            try {
                                val result = TestDataImporter.import(context)
                                periods = periodDao.getAll()
                                temperatures = temperatureDao.getAll()
                                importMessage = "Dodano ${result.periodsAdded} miesiączek i " +
                                        "${result.temperaturesAdded} pomiarów BBT."
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                importMessage = "Błąd importu: ${e.localizedMessage}"
                            } finally {
                                importing = false
                            }
                        }
                    }
                ) {
                    if (importing) {
                        CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(if (importing) "Importowanie..." else "Importuj dane testowe")
                }
                if (importMessage.isNotEmpty()) Text(importMessage)
            }
        }

        Spacer(Modifier.height(24.dp))
        Text("Predykcja miesiączki – ML", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(12.dp))
        PredictionComparisonCard(prediction, predictionLoading, predictionError)
        Spacer(Modifier.height(24.dp))

        Text("Kalendarz menstruacyjny", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(12.dp))
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    TextButton(onClick = { month = month.minusMonths(1) }) { Text("‹") }
                    Text(
                        month.atDay(1).format(monthFormat)
                            .replaceFirstChar { it.titlecase(polish) },
                        style = MaterialTheme.typography.titleMedium
                    )
                    TextButton(onClick = { month = month.plusMonths(1) }) { Text("›") }
                }
                MenstrualCalendar(
                    displayedMonth = month,
                    periods = periods,
                    selectedStart = periodStart,
                    selectedEnd = periodEnd,
                    onDayClick = { clicked ->
                        val start = periodStart
                        if (start == null || periodEnd != null || clicked.isBefore(start)) {
                            periodStart = clicked
                            periodEnd = null
                        } else periodEnd = clicked
                        periodMessage = ""
                    }
                )
            }
        }
        Spacer(Modifier.height(12.dp))
        Text("Wybierz pierwszy i ostatni dzień miesiączki.", textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text("Początek: ${periodStart?.format(dateFormat) ?: "nie wybrano"}")
        Text("Koniec: ${periodEnd?.format(dateFormat) ?: "nie wybrano"}")
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(
            value = periodNotes,
            onValueChange = { periodNotes = it },
            label = { Text("Notatki (opcjonalnie)") },
            modifier = Modifier.fillMaxWidth(),
            maxLines = 3
        )
        Spacer(Modifier.height(12.dp))
        Button(
            modifier = Modifier.fillMaxWidth(),
            onClick = {
                val start = periodStart
                val end = periodEnd
                when {
                    start == null || end == null ->
                        periodMessage = "Wybierz początek i koniec miesiączki."
                    end.isBefore(start) ->
                        periodMessage = "Nieprawidłowy zakres dat."
                    periods.any { entry ->
                        val oldStart = entry.startDate.asDate()
                        val oldEnd = (entry.endDate ?: entry.startDate).asDate()
                        !end.isBefore(oldStart) && !start.isAfter(oldEnd)
                    } -> periodMessage = "Ten zakres pokrywa się z istniejącą miesiączką."
                    else -> scope.launch {
                        try {
                            periodDao.insert(
                                PeriodEntry(
                                    startDate = start.asMillis(),
                                    endDate = end.asMillis(),
                                    notes = periodNotes.trim()
                                )
                            )
                            periods = periodDao.getAll()
                            periodStart = null
                            periodEnd = null
                            periodNotes = ""
                            periodMessage = "Zapisano miesiączkę. Prognoza zostanie odświeżona."
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            periodMessage = "Błąd zapisu: ${e.localizedMessage}"
                        }
                    }
                }
            }
        ) { Text("Zapisz miesiączkę") }
        TextButton(onClick = {
            periodStart = null
            periodEnd = null
            periodMessage = ""
        }) { Text("Wyczyść zaznaczenie") }
        if (periodMessage.isNotBlank()) Text(periodMessage)

        Spacer(Modifier.height(16.dp))
        Text("Zapisane miesiączki", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))
        if (periods.isEmpty()) Text("Brak zapisanych miesiączek.")
        val sortedPeriods = periods.sortedByDescending { it.startDate }
        sortedPeriods.take(visiblePeriodCount).forEach { entry ->
            val start = entry.startDate.asDate()
            val end = (entry.endDate ?: entry.startDate).asDate()
            Card(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text(
                        "${start.format(dateFormat)} – ${end.format(dateFormat)}",
                        style = MaterialTheme.typography.titleSmall
                    )
                    if (entry.notes.isNotBlank()) Text(entry.notes)
                    TextButton(onClick = {
                        scope.launch {
                            try {
                                periodDao.delete(entry)
                                periods = periodDao.getAll()
                                periodMessage = "Usunięto miesiączkę."
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                periodMessage = "Błąd usuwania: ${e.localizedMessage}"
                            }
                        }
                    }) { Text("Usuń") }
                }
            }
        }

        if (sortedPeriods.size > 4) {
            Text(
                "Wyświetlono ${minOf(visiblePeriodCount, sortedPeriods.size)} z ${sortedPeriods.size}",
                style = MaterialTheme.typography.bodySmall
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.Center
            ) {
                if (visiblePeriodCount < sortedPeriods.size) {
                    TextButton(onClick = { visiblePeriodCount += 4 }) {
                        Text("Pokaż 4 kolejne")
                    }
                }
                if (visiblePeriodCount > 4) {
                    TextButton(onClick = { visiblePeriodCount = 4 }) {
                        Text("Zwiń listę")
                    }
                }
            }
        }

        HorizontalDivider(modifier = Modifier.padding(vertical = 24.dp))
        Text("Dodaj pomiar BBT", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(
            value = temperatureInput,
            onValueChange = { temperatureInput = it },
            label = { Text("Temperatura (°C)") },
            placeholder = { Text("np. 36,55") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
            singleLine = true,
            modifier = Modifier.fillMaxWidth()
        )
        Spacer(Modifier.height(12.dp))
        OutlinedButton(
            modifier = Modifier.fillMaxWidth(),
            onClick = {
                DatePickerDialog(
                    context,
                    { _, year, monthIndex, day ->
                        temperatureDate = LocalDate.of(year, monthIndex + 1, day)
                    },
                    temperatureDate.year,
                    temperatureDate.monthValue - 1,
                    temperatureDate.dayOfMonth
                ).show()
            }
        ) { Text("Data: ${temperatureDate.format(dateFormat)}") }
        OutlinedButton(
            modifier = Modifier.fillMaxWidth(),
            onClick = {
                TimePickerDialog(
                    context,
                    { _, hour, minute -> temperatureTime = LocalTime.of(hour, minute) },
                    temperatureTime.hour,
                    temperatureTime.minute,
                    true
                ).show()
            }
        ) { Text("Godzina: ${temperatureTime.format(timeFormat)}") }
        Spacer(Modifier.height(12.dp))
        Button(
            modifier = Modifier.fillMaxWidth(),
            onClick = {
                val value = temperatureInput.trim().replace(',', '.').toDoubleOrNull()
                if (value == null || !value.isFinite() || value !in 30.0..45.0) {
                    temperatureMessage = "Podaj poprawną temperaturę."
                } else {
                    scope.launch {
                        try {
                            val timestamp = LocalDateTime.of(temperatureDate, temperatureTime)
                                .atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
                            temperatureDao.insert(
                                TemperatureEntry(
                                    measuredAt = timestamp,
                                    temperatureCelsius = value,
                                    source = "MANUAL"
                                )
                            )
                            temperatures = temperatureDao.getAll()
                            temperatureInput = ""
                            temperatureMessage = "Zapisano BBT. Prognoza zostanie odświeżona."
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            temperatureMessage = "Błąd zapisu: ${e.localizedMessage}"
                        }
                    }
                }
            }
        ) { Text("Zapisz pomiar BBT") }
        if (temperatureMessage.isNotBlank()) {
            Spacer(Modifier.height(8.dp))
            Text(temperatureMessage)
        }

        Spacer(Modifier.height(20.dp))
        Text("Historia BBT (${temperatures.size})", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))
        if (temperatures.isEmpty()) Text("Brak zapisanych pomiarów.")
        val sortedTemperatures = temperatures.sortedByDescending { it.measuredAt }
        sortedTemperatures.take(visibleTemperatureCount).forEach { entry ->
            val dateTime = Instant.ofEpochMilli(entry.measuredAt)
                .atZone(ZoneId.systemDefault()).format(dateTimeFormat)
            Card(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text("${number(entry.temperatureCelsius)} °C", style = MaterialTheme.typography.titleMedium)
                    Text(dateTime)
                    Text("Źródło: ${entry.source}", style = MaterialTheme.typography.bodySmall)
                }
            }
        }

        if (sortedTemperatures.size > 4) {
            Text(
                "Wyświetlono ${minOf(visibleTemperatureCount, sortedTemperatures.size)} z ${sortedTemperatures.size}",
                style = MaterialTheme.typography.bodySmall
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.Center
            ) {
                if (visibleTemperatureCount < sortedTemperatures.size) {
                    TextButton(onClick = { visibleTemperatureCount += 4 }) {
                        Text("Pokaż 4 kolejne")
                    }
                }
                if (visibleTemperatureCount > 4) {
                    TextButton(onClick = { visibleTemperatureCount = 4 }) {
                        Text("Zwiń listę")
                    }
                }
            }
        }

        HorizontalDivider(modifier = Modifier.padding(vertical = 24.dp))
        Text("Health Connect", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(12.dp))
        Text(healthText)
        Spacer(Modifier.height(12.dp))
        Button(
            enabled = healthAvailable,
            modifier = Modifier.fillMaxWidth(),
            onClick = {
                val client = healthClient
                if (client != null) scope.launch {
                    try {
                        val granted = client.permissionController.getGrantedPermissions()
                        if (granted.containsAll(permissions)) {
                            healthText = readTemperatureFromHealthConnect(client)
                        } else {
                            permissionLauncher.launch(permissions)
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        healthText = "Błąd Health Connect: ${e.localizedMessage}"
                    }
                }
            }
        ) { Text("Pobierz temperaturę z Health Connect") }
        if (!healthAvailable) {
            Spacer(Modifier.height(8.dp))
            Text("Health Connect jest niedostępny.")
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun PredictionComparisonCard(
    prediction: CyclePredictionResult?,
    loading: Boolean,
    error: String?
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            when {
                loading -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(12.dp))
                        Text("Trenowanie modeli...")
                    }
                }
                error != null -> Text(error)
                prediction == null -> Text("Wczytywanie danych...")
                prediction.predictedPeriodDate == null -> {
                    Text("Prognoza niedostępna", style = MaterialTheme.typography.titleMedium)
                    Text(prediction.message)
                }
                else -> {
                    Text("Szacowana następna miesiączka", style = MaterialTheme.typography.titleMedium)
                    Text(
                        prediction.predictedPeriodDate.format(dateFormat),
                        style = MaterialTheme.typography.headlineMedium,
                        color = MaterialTheme.colorScheme.primary
                    )
                    prediction.predictedCycleLength?.let {
                        Text("Przewidywana długość cyklu: ${number(it)} dni")
                    }
                    Text(
                        prediction.bestModelName?.let { "Najlepszy model według MAE: $it" }
                            ?: "Za mało danych, aby porównać modele."
                    )
                    HorizontalDivider()
                    Text("Porównanie 3 modeli", style = MaterialTheme.typography.titleMedium)
                    prediction.modelPredictions.forEach { model ->
                        ModelResultCard(model, model.modelName == prediction.bestModelName)
                    }
                    HorizontalDivider()
                    Text("Przykłady treningowe: ${prediction.trainingCycles}")
                    Text("Cykle walidacyjne: ${prediction.validationCycles}")
                    prediction.baselineMae?.let {
                        Text("MAE średniej historycznej: ${number(it)} dni")
                    }
                    Text(prediction.message, style = MaterialTheme.typography.bodySmall)
                }
            }
            HorizontalDivider()
            Text(
                "Prognoza eksperymentalna — nie służy do diagnostyki ani antykoncepcji.",
                style = MaterialTheme.typography.bodySmall
            )
        }
    }
}

@Composable
private fun ModelResultCard(model: ModelPrediction, isBest: Boolean) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = if (isBest) MaterialTheme.colorScheme.primaryContainer
            else MaterialTheme.colorScheme.surfaceVariant
        )
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
            Text(
                if (isBest) "${model.modelName} (najniższe MAE)" else model.modelName,
                style = MaterialTheme.typography.titleSmall
            )
            Text("Prognoza: ${model.predictedPeriodDate.format(dateFormat)}")
            Text("Długość cyklu: ${number(model.predictedCycleLength)} dni")
            if (model.mae != null) {
                Text("MAE: ${number(model.mae)} dni")
                model.rmse?.let { Text("RMSE: ${number(it)} dni") }
                Text("R²: ${model.r2?.let { number(it) } ?: "nieokreślone"}")
            } else {
                Text("Brak metryk walidacyjnych.")
            }
        }
    }
}

@Composable
fun MenstrualCalendar(
    displayedMonth: YearMonth,
    periods: List<PeriodEntry>,
    selectedStart: LocalDate?,
    selectedEnd: LocalDate?,
    onDayClick: (LocalDate) -> Unit
) {
    val dayLabels = listOf("Pn", "Wt", "Śr", "Cz", "Pt", "So", "Nd")
    Row(modifier = Modifier.fillMaxWidth()) {
        dayLabels.forEach { label ->
            Text(
                label,
                modifier = Modifier.weight(1f),
                textAlign = TextAlign.Center,
                style = MaterialTheme.typography.labelMedium
            )
        }
    }
    Spacer(Modifier.height(8.dp))
    val offset = displayedMonth.atDay(1).dayOfWeek.value - 1
    val days = displayedMonth.lengthOfMonth()
    val rows = (offset + days + 6) / 7
    for (week in 0 until rows) {
        Row(modifier = Modifier.fillMaxWidth()) {
            for (weekday in 0..6) {
                val day = week * 7 + weekday - offset + 1
                if (day in 1..days) {
                    val date = displayedMonth.atDay(day)
                    val isPeriod = periods.any { entry ->
                        val start = entry.startDate.asDate()
                        val end = (entry.endDate ?: entry.startDate).asDate()
                        !date.isBefore(start) && !date.isAfter(end)
                    }
                    val selected = when {
                        selectedStart == null -> false
                        selectedEnd == null -> date == selectedStart
                        else -> !date.isBefore(selectedStart) && !date.isAfter(selectedEnd)
                    }
                    val background = when {
                        selected -> MaterialTheme.colorScheme.primaryContainer
                        isPeriod -> MaterialTheme.colorScheme.tertiaryContainer
                        else -> MaterialTheme.colorScheme.surface
                    }
                    Surface(
                        onClick = { onDayClick(date) },
                        modifier = Modifier.weight(1f).padding(2.dp).aspectRatio(1f),
                        color = background,
                        shape = RoundedCornerShape(8.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) { Text(day.toString()) }
                    }
                } else {
                    Spacer(modifier = Modifier.weight(1f).padding(2.dp).aspectRatio(1f))
                }
            }
        }
    }
    Spacer(Modifier.height(12.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        Surface(
            modifier = Modifier.size(16.dp),
            color = MaterialTheme.colorScheme.tertiaryContainer,
            shape = RoundedCornerShape(4.dp)
        ) {}
        Text("Miesiączka", style = MaterialTheme.typography.labelSmall)
        Surface(
            modifier = Modifier.size(16.dp),
            color = MaterialTheme.colorScheme.primaryContainer,
            shape = RoundedCornerShape(4.dp)
        ) {}
        Text("Zaznaczenie", style = MaterialTheme.typography.labelSmall)
    }
}

suspend fun readTemperatureFromHealthConnect(client: HealthConnectClient): String {
    return try {
        val now = Instant.now()
        val response = client.readRecords(
            ReadRecordsRequest(
                recordType = BasalBodyTemperatureRecord::class,
                timeRangeFilter = TimeRangeFilter.between(
                    now.minus(7, ChronoUnit.DAYS), now
                )
            )
        )
        val latest = response.records.maxByOrNull { it.time }
        if (latest == null) "Brak pomiarów BBT z ostatnich 7 dni."
        else "Ostatni pomiar BBT: ${number(latest.temperature.inCelsius)} °C"
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        "Błąd odczytu: ${e.localizedMessage}"
    }
}

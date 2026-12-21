package com.wat.cycletracker

import android.app.DatePickerDialog
import android.app.TimePickerDialog
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.health.connect.client.PermissionController
import com.wat.cycletracker.data.DatabaseProvider
import com.wat.cycletracker.data.HealthConnectSyncManager
import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import com.wat.cycletracker.data.TestDataImporter
import com.wat.cycletracker.ml.CyclePredictionRepository
import com.wat.cycletracker.ml.CyclePredictionResult
import com.wat.cycletracker.ui.prediction.PredictionScreen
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
import java.util.Locale
import kotlin.math.roundToInt
import androidx.activity.result.contract.ActivityResultContracts
import com.wat.cycletracker.data.JsonSaveManager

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
                CycleTrackerApp()
            }
        }
    }
}

@Composable
fun CycleTrackerApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val database = remember(context) { DatabaseProvider.getDatabase(context) }
    val periodDao = remember(database) { database.periodDao() }
    val temperatureDao = remember(database) { database.temperatureDao() }
    val repository = remember(context) { CyclePredictionRepository(context) }

    var showPredictionScreen by rememberSaveable { mutableStateOf(false) }
    var predictionRefreshTick by remember { mutableIntStateOf(0) }

    var periods by remember { mutableStateOf<List<PeriodEntry>>(emptyList()) }
    var temperatures by remember { mutableStateOf<List<TemperatureEntry>>(emptyList()) }
    var dataLoaded by remember { mutableStateOf(false) }
    var loadError by remember { mutableStateOf<String?>(null) }

    var prediction by remember { mutableStateOf<CyclePredictionResult?>(null) }
    var predictionLoading by remember { mutableStateOf(false) }
    var predictionError by remember { mutableStateOf<String?>(null) }

    val healthAvailable = remember(context) { HealthConnectSyncManager.isAvailable(context) }
    var healthText by remember {
        mutableStateOf(
            if (healthAvailable) "Synchronizacja z Health Connect..."
            else "Health Connect jest niedostępny."
        )
    }
    var healthSyncing by remember { mutableStateOf(false) }
    var startupHealthSyncDone by rememberSaveable { mutableStateOf(false) }

    suspend fun runHealthSync() {
        healthSyncing = true
        try {
            val result = HealthConnectSyncManager.syncTemperatures(context, temperatureDao)
            healthText = result.statusMessage
            if (result.newlyImported > 0) {
                temperatures = temperatureDao.getAll()
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            healthText = "Błąd Health Connect: ${e.localizedMessage}"
        } finally {
            healthSyncing = false
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = PermissionController.createRequestPermissionResultContract()
    ) { granted ->
        val hasAnyTempPermission =
            HealthConnectSyncManager.bodyTemperaturePermission in granted ||
                HealthConnectSyncManager.basalTemperaturePermission in granted
        if (hasAnyTempPermission) {
            scope.launch { runHealthSync() }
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
            loadError = "Błąd wczytywania danych: ${e.localizedMessage}"
        } finally {
            dataLoaded = true
        }
    }

    // Automatyczne pobieranie danych z Health Connect przy uruchomieniu aplikacji.
    LaunchedEffect(dataLoaded, healthAvailable) {
        if (!dataLoaded || startupHealthSyncDone) return@LaunchedEffect
        startupHealthSyncDone = true

        if (!healthAvailable) {
            healthText = "Health Connect jest niedostępny."
            return@LaunchedEffect
        }

        if (HealthConnectSyncManager.hasAnyTemperaturePermission(context)) {
            runHealthSync()
        } else {
            healthText = "Oczekiwanie na uprawnienia Health Connect..."
            permissionLauncher.launch(HealthConnectSyncManager.requiredPermissions)
        }
    }

    // Nowe dane w Room lub ręczne odświeżenie = nowe obliczenie prognozy.
    // Anulowanie starszej korutyny nie jest pokazywane jako błąd.
    LaunchedEffect(dataLoaded, periods, temperatures, predictionRefreshTick, repository) {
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

    if (showPredictionScreen) {
        PredictionScreen(
            prediction = prediction,
            loading = predictionLoading,
            error = predictionError,
            onBack = { showPredictionScreen = false },
            onRefresh = { predictionRefreshTick++ }
        )
    } else {
        Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
            CycleTrackerScreen(
                modifier = Modifier.padding(innerPadding),
                periods = periods,
                temperatures = temperatures,
                dataLoaded = dataLoaded,
                initialLoadError = loadError,
                prediction = prediction,
                predictionLoading = predictionLoading,
                predictionError = predictionError,
                healthAvailable = healthAvailable,
                healthText = healthText,
                healthSyncing = healthSyncing,
                onSyncHealthConnect = {
                    if (healthAvailable && !healthSyncing) {
                        scope.launch {
                            if (HealthConnectSyncManager.hasAnyTemperaturePermission(context)) {
                                runHealthSync()
                            } else {
                                permissionLauncher.launch(HealthConnectSyncManager.requiredPermissions)
                            }
                        }
                    }
                },
                onPeriodsChanged = { periods = it },
                onTemperaturesChanged = { temperatures = it },
                onOpenPredictionScreen = { showPredictionScreen = true }
            )
        }
    }
}

@Composable
fun CycleTrackerScreen(
    modifier: Modifier = Modifier,
    periods: List<PeriodEntry>,
    temperatures: List<TemperatureEntry>,
    dataLoaded: Boolean,
    initialLoadError: String?,
    prediction: CyclePredictionResult?,
    predictionLoading: Boolean,
    predictionError: String?,
    healthAvailable: Boolean,
    healthText: String,
    healthSyncing: Boolean,
    onSyncHealthConnect: () -> Unit,
    onPeriodsChanged: (List<PeriodEntry>) -> Unit,
    onTemperaturesChanged: (List<TemperatureEntry>) -> Unit,
    onOpenPredictionScreen: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val database = remember(context) { DatabaseProvider.getDatabase(context) }
    val periodDao = remember(database) { database.periodDao() }
    val temperatureDao = remember(database) { database.temperatureDao() }

    var importMessage by remember { mutableStateOf("") }
    var importing by remember { mutableStateOf(false) }
    var clearingTemperatures by remember { mutableStateOf(false) }
    var showClearTemperaturesDialog by remember { mutableStateOf(false) }

    // Sekcja predykcji domyślnie zwinięta do rozwinięcia.
    var predictionExpanded by rememberSaveable { mutableStateOf(false) }

    // Początkowo pokazujemy po 4 najnowsze wpisy.
    var visiblePeriodCount by remember { mutableIntStateOf(4) }
    var visibleTemperatureCount by remember { mutableIntStateOf(4) }

    var month by remember { mutableStateOf(YearMonth.now()) }
    var periodStart by remember { mutableStateOf<LocalDate?>(null) }
    var periodEnd by remember { mutableStateOf<LocalDate?>(null) }
    var periodNotes by remember { mutableStateOf("") }
    var periodMessage by remember(initialLoadError) { mutableStateOf(initialLoadError.orEmpty()) }

    var temperatureInput by remember { mutableStateOf("") }
    var temperatureDate by remember { mutableStateOf(LocalDate.now()) }
    var temperatureTime by remember {
        mutableStateOf(LocalTime.now().withSecond(0).withNano(0))
    }
    var temperatureMessage by remember { mutableStateOf("") }

    var backupMessage by remember { mutableStateOf("") }
    var backupBusy by remember { mutableStateOf(false) }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json")
    ) { uri ->
        if (uri != null) {
            scope.launch {
                backupBusy = true
                backupMessage = ""
                JsonSaveManager.exportToJson(context, uri)
                    .onSuccess {
                        backupMessage = "Wyeksportowano kopię zapasową do JSON."
                    }
                    .onFailure { e ->
                        backupMessage = "Błąd eksportu: ${e.localizedMessage}"
                    }
                backupBusy = false
            }
        }
    }

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            scope.launch {
                backupBusy = true
                backupMessage = ""
                JsonSaveManager.importFromJson(context, uri)
                    .onSuccess { result ->
                        onPeriodsChanged(periodDao.getAll())
                        onTemperaturesChanged(temperatureDao.getAll())
                        backupMessage = "Zaimportowano ${result.periodsAdded} miesiączek i ${result.temperaturesAdded} pomiarów BBT."
                    }
                    .onFailure { e ->
                        backupMessage = "Błąd importu: ${e.localizedMessage}"
                    }
                backupBusy = false
            }
        }
    }

    Column(
        modifier = modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            "CycleTracker",
            style = MaterialTheme.typography.headlineMedium,
            color = MaterialTheme.colorScheme.primary
        )
        Spacer(Modifier.height(20.dp))

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text("Dane demonstracyjne", style = MaterialTheme.typography.titleMedium)
                Text("Importuje 13 okresów miesiączek z pliku kalendarz.xlsx (12.2025–11.2026) do testowania modeli.")
                Button(
                    enabled = dataLoaded && !importing && !clearingTemperatures,
                    modifier = Modifier.fillMaxWidth(),
                    onClick = {
                        scope.launch {
                            importing = true
                            importMessage = ""
                            try {
                                val result = TestDataImporter.import(context)
                                onPeriodsChanged(periodDao.getAll())
                                onTemperaturesChanged(temperatureDao.getAll())
                                importMessage = "Zaimportowano ${result.periodsAdded} miesiączek z kalendarz.xlsx."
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
                OutlinedButton(
                    enabled = dataLoaded && !importing && !clearingTemperatures && temperatures.isNotEmpty(),
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.outlinedButtonColors(
                        contentColor = MaterialTheme.colorScheme.error
                    ),
                    onClick = { showClearTemperaturesDialog = true }
                ) {
                    if (clearingTemperatures) {
                        CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(
                        if (clearingTemperatures) "Czyszczenie temperatur..."
                        else "Wyczyść dane temperatury (${temperatures.size})"
                    )
                }
                if (importMessage.isNotEmpty()) Text(importMessage)
            }
        }

        Spacer(Modifier.height(16.dp))
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text("Dane miesiączek", style = MaterialTheme.typography.titleMedium)
                Text("Eksportuj lub zaimportuj wszystkie zapisane miesiączki.")
                Button(
                    enabled = dataLoaded && !backupBusy && !importing && !clearingTemperatures,
                    modifier = Modifier.fillMaxWidth(),
                    onClick = { exportLauncher.launch("cycletracker_backup.json") }
                ) {
                    if (backupBusy) {
                        CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(if (backupBusy) "Eksportowanie..." else "Eksportuj dane")
                }
                OutlinedButton(
                    enabled = dataLoaded && !backupBusy && !importing && !clearingTemperatures,
                    modifier = Modifier.fillMaxWidth(),
                    onClick = { importLauncher.launch(arrayOf("application/json")) }
                ) {
                    Text("Importuj dane")
                }
                if (backupMessage.isNotEmpty()) {
                    Text(backupMessage)
                }
            }
        }

        Spacer(Modifier.height(20.dp))
        CollapsiblePredictionCard(
            expanded = predictionExpanded,
            onToggleExpanded = { predictionExpanded = !predictionExpanded },
            prediction = prediction,
            loading = predictionLoading,
            error = predictionError,
            onOpenPredictionScreen = onOpenPredictionScreen
        )
        Spacer(Modifier.height(24.dp))

        val predictedPeriodRanges = remember(prediction) {
            buildPredictedPeriodRanges(prediction)
        }
        val futureForecasts = prediction?.futureForecasts.orEmpty()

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
                    predictedRanges = predictedPeriodRanges,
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
                if (futureForecasts.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    HorizontalDivider()
                    Spacer(Modifier.height(6.dp))
                    Text(
                        "Prognoza wielomiesięczna (łańcuchowa):",
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Spacer(Modifier.height(4.dp))
                    futureForecasts.forEach { forecast ->
                        val forecastMonth = YearMonth.from(forecast.predictedStartDate)
                        val isDisplayed = month == forecastMonth
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                "#${forecast.stepIndex}  ${forecast.predictedStartDate.format(dateFormat)} – ${forecast.predictedEndDate.format(dateFormat)} (~${forecast.predictedCycleLength.roundToInt()} d)",
                                style = MaterialTheme.typography.labelSmall,
                                color = if (isDisplayed) MaterialTheme.colorScheme.primary
                                else MaterialTheme.colorScheme.onSurfaceVariant,
                                fontWeight = if (isDisplayed) FontWeight.SemiBold else FontWeight.Normal,
                                modifier = Modifier.weight(1f)
                            )
                            TextButton(
                                onClick = { month = forecastMonth },
                                enabled = !isDisplayed,
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                            ) {
                                Text(if (isDisplayed) "Widok" else "Pokaż")
                            }
                        }
                    }
                }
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
                            onPeriodsChanged(periodDao.getAll())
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
                                onPeriodsChanged(periodDao.getAll())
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
                            onTemperaturesChanged(temperatureDao.getAll())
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
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Historia BBT (${temperatures.size})", style = MaterialTheme.typography.titleMedium)
            if (temperatures.isNotEmpty()) {
                TextButton(
                    enabled = !clearingTemperatures,
                    onClick = { showClearTemperaturesDialog = true },
                    colors = ButtonDefaults.textButtonColors(
                        contentColor = MaterialTheme.colorScheme.error
                    )
                ) {
                    Text("Wyczyść wszystkie")
                }
            }
        }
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
            enabled = healthAvailable && !healthSyncing,
            modifier = Modifier.fillMaxWidth(),
            onClick = onSyncHealthConnect
        ) {
            if (healthSyncing) {
                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                Spacer(Modifier.width(8.dp))
            }
            Text(
                if (healthSyncing) "Pobieranie z Health Connect..."
                else "Pobierz temperaturę z Health Connect"
            )
        }
        if (!healthAvailable) {
            Spacer(Modifier.height(8.dp))
            Text("Health Connect jest niedostępny.")
        }
        Spacer(Modifier.height(24.dp))
    }

    if (showClearTemperaturesDialog) {
        AlertDialog(
            onDismissRequest = { if (!clearingTemperatures) showClearTemperaturesDialog = false },
            title = { Text("Wyczyścić dane temperatury?") },
            text = {
                Text(
                    "Usunie to wszystkie ${temperatures.size} zapisanych pomiarów temperatury BBT " +
                            "(ręczne, testowe oraz zsynchronizowane z Health Connect). " +
                            "Zapisane miesiączki pozostaną bez zmian."
                )
            },
            confirmButton = {
                TextButton(
                    enabled = !clearingTemperatures,
                    colors = ButtonDefaults.textButtonColors(
                        contentColor = MaterialTheme.colorScheme.error
                    ),
                    onClick = {
                        scope.launch {
                            clearingTemperatures = true
                            try {
                                val deletedCount = temperatureDao.deleteAll()
                                onTemperaturesChanged(temperatureDao.getAll())
                                temperatureMessage = "Usunięto $deletedCount pomiarów temperatury BBT."
                                importMessage = "Wyczyszczono $deletedCount pomiarów temperatury BBT."
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                temperatureMessage = "Błąd czyszczenia temperatur: ${e.localizedMessage}"
                            } finally {
                                clearingTemperatures = false
                                showClearTemperaturesDialog = false
                            }
                        }
                    }
                ) {
                    Text("Wyczyść")
                }
            },
            dismissButton = {
                TextButton(
                    enabled = !clearingTemperatures,
                    onClick = { showClearTemperaturesDialog = false }
                ) {
                    Text("Anuluj")
                }
            }
        )
    }
}

@Composable
private fun CollapsiblePredictionCard(
    expanded: Boolean,
    onToggleExpanded: () -> Unit,
    prediction: CyclePredictionResult?,
    loading: Boolean,
    error: String?,
    onOpenPredictionScreen: () -> Unit
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onToggleExpanded)
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "Predykcja miesiączki – ML",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold
                    )
                    val subtitle = when {
                        expanded -> "Zwiń sekcję predykcji"
                        loading -> "Obliczanie prognozy..."
                        else -> "Sekcja ukryta — dotknij, aby rozwinąć"
                    }
                    Text(
                        subtitle,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                Icon(
                    imageVector = if (expanded) Icons.Filled.KeyboardArrowUp
                    else Icons.Filled.KeyboardArrowDown,
                    contentDescription = if (expanded) "Zwiń" else "Rozwiń"
                )
            }

            AnimatedVisibility(visible = expanded) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 16.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    HorizontalDivider()
                    when {
                        loading -> {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    strokeWidth = 2.dp
                                )
                                Spacer(Modifier.width(12.dp))
                                Text("Trenowanie modeli...")
                            }
                        }
                        error != null -> Text(error)
                        prediction == null -> Text("Wczytywanie danych...")
                        prediction.predictedPeriodDate == null -> {
                            Text(
                                "Prognoza niedostępna",
                                style = MaterialTheme.typography.titleSmall
                            )
                            Text(
                                prediction.message,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        else -> {
                            Text(
                                "Szacowana następna miesiączka",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Text(
                                prediction.predictedPeriodDate.format(dateFormat),
                                style = MaterialTheme.typography.headlineSmall,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.primary
                            )
                            prediction.predictedCycleLength?.let {
                                Text(
                                    "Przewidywana długość cyklu: ${number(it)} dni",
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            }
                            prediction.bestModelName?.let {
                                Text(
                                    "Model: $it • ${prediction.adaptationMode.label}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            if (prediction.futureForecasts.size > 1) {
                                val nextDates = prediction.futureForecasts
                                    .drop(1)
                                    .joinToString(", ") { it.predictedStartDate.format(dateFormat) }
                                Text(
                                    "Kolejne prognozy: $nextDates",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }

                    Button(
                        modifier = Modifier.fillMaxWidth(),
                        onClick = onOpenPredictionScreen
                    ) {
                        Text("Otwórz widok predykcji, statystyk i wykresów")
                        Spacer(Modifier.width(8.dp))
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowForward,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                    }

                    Text(
                        "Prognoza eksperymentalna — nie służy do diagnostyki ani antykoncepcji.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }
    }
}

private fun buildPredictedPeriodRanges(
    prediction: CyclePredictionResult?
): List<ClosedRange<LocalDate>> {
    if (prediction == null) return emptyList()
    if (prediction.futureForecasts.isNotEmpty()) {
        return prediction.futureForecasts.map { it.predictedStartDate..it.predictedEndDate }
    }
    val start = prediction.predictedPeriodDate ?: return emptyList()
    val durationDays = (prediction.cycleStatistics.averagePeriodDuration?.roundToInt() ?: 5)
        .coerceIn(1, 10)
    return listOf(start..start.plusDays((durationDays - 1).toLong()))
}

@Composable
fun MenstrualCalendar(
    displayedMonth: YearMonth,
    periods: List<PeriodEntry>,
    predictedRanges: List<ClosedRange<LocalDate>> = emptyList(),
    selectedStart: LocalDate?,
    selectedEnd: LocalDate?,
    onDayClick: (LocalDate) -> Unit
) {
    val predictedBorderColor = MaterialTheme.colorScheme.tertiary
    val dayLabels = listOf("Pn", "Wt", "Śr", "Cz", "Pt", "So", "Nd")
    Row(modifier = Modifier.fillMaxWidth()) {
        dayLabels.forEach { label ->
            Text(
                label,
                modifier = Modifier.weight(1f),
                textAlign = TextAlign.Center,
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary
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
                    val isPredicted = !isPeriod && predictedRanges.any { range ->
                        date in range
                    }
                    val selected = when {
                        selectedStart == null -> false
                        selectedEnd == null -> date == selectedStart
                        else -> !date.isBefore(selectedStart) && !date.isAfter(selectedEnd)
                    }
                    val background = when {
                        selected -> MaterialTheme.colorScheme.primaryContainer
                        isPeriod -> MaterialTheme.colorScheme.tertiaryContainer
                        isPredicted -> MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.7f)
                        else -> MaterialTheme.colorScheme.surface
                    }
                    val contentColor = when {
                        selected -> MaterialTheme.colorScheme.onPrimaryContainer
                        isPeriod -> MaterialTheme.colorScheme.onTertiaryContainer
                        isPredicted -> MaterialTheme.colorScheme.onSecondaryContainer
                        else -> MaterialTheme.colorScheme.onSurface
                    }
                    val dashedBorderModifier = if (isPredicted && !selected) {
                        Modifier.drawWithContent {
                            drawContent()
                            val strokePx = 1.4.dp.toPx()
                            val radiusPx = 8.dp.toPx()
                            drawRoundRect(
                                color = predictedBorderColor,
                                cornerRadius = CornerRadius(radiusPx, radiusPx),
                                style = Stroke(
                                    width = strokePx,
                                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f), 0f)
                                )
                            )
                        }
                    } else {
                        Modifier
                    }
                    Surface(
                        onClick = { onDayClick(date) },
                        modifier = Modifier
                            .weight(1f)
                            .padding(2.dp)
                            .aspectRatio(1f)
                            .then(dashedBorderModifier),
                        color = background,
                        contentColor = contentColor,
                        border = if (selected) {
                            BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary)
                        } else null,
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
    Row(
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Surface(
            modifier = Modifier.size(16.dp),
            color = MaterialTheme.colorScheme.tertiaryContainer,
            shape = RoundedCornerShape(4.dp)
        ) {}
        Text("Miesiączka", style = MaterialTheme.typography.labelSmall)
        Surface(
            modifier = Modifier
                .size(16.dp)
                .drawWithContent {
                    drawContent()
                    val strokePx = 1.2.dp.toPx()
                    val radiusPx = 4.dp.toPx()
                    drawRoundRect(
                        color = predictedBorderColor,
                        cornerRadius = CornerRadius(radiusPx, radiusPx),
                        style = Stroke(
                            width = strokePx,
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(5f, 4f), 0f)
                        )
                    )
                },
            color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.7f),
            shape = RoundedCornerShape(4.dp)
        ) {}
        Text("Prognoza", style = MaterialTheme.typography.labelSmall)
        Surface(
            modifier = Modifier.size(16.dp),
            color = MaterialTheme.colorScheme.primaryContainer,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary),
            shape = RoundedCornerShape(4.dp)
        ) {}
        Text("Zaznaczenie", style = MaterialTheme.typography.labelSmall)
    }
}
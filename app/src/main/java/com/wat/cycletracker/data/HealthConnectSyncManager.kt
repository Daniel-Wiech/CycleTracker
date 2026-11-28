package com.wat.cycletracker.data

import android.content.Context
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.permission.HealthPermission
import androidx.health.connect.client.records.BasalBodyTemperatureRecord
import androidx.health.connect.client.records.BodyTemperatureRecord
import androidx.health.connect.client.request.ReadRecordsRequest
import androidx.health.connect.client.time.TimeRangeFilter
import kotlinx.coroutines.CancellationException
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale

data class HealthSyncResult(
    val statusMessage: String,
    val totalFound: Int = 0,
    val newlyImported: Int = 0,
    val hasPermissions: Boolean = true
)

private data class HealthTempReading(
    val celsius: Double,
    val time: Instant,
    val sourcePackage: String,
    val typeLabel: String
)

/**
 * Odpowiada za pobieranie pomiarów temperatury z Health Connect
 * i zapisywanie nowych wpisów w lokalnej bazie Room (bez duplikatów).
 */
object HealthConnectSyncManager {

    private val polishLocale = Locale.forLanguageTag("pl-PL")
    private val dateTimeFormat = DateTimeFormatter.ofPattern("dd.MM.yyyy HH:mm")

    val bodyTemperaturePermission: String =
        HealthPermission.getReadPermission(BodyTemperatureRecord::class)

    val basalTemperaturePermission: String =
        HealthPermission.getReadPermission(BasalBodyTemperatureRecord::class)

    val requiredPermissions: Set<String> = setOf(
        bodyTemperaturePermission,
        basalTemperaturePermission
    )

    fun isAvailable(context: Context): Boolean =
        HealthConnectClient.getSdkStatus(context) == HealthConnectClient.SDK_AVAILABLE

    suspend fun hasAnyTemperaturePermission(context: Context): Boolean {
        if (!isAvailable(context)) return false
        return try {
            val client = HealthConnectClient.getOrCreate(context)
            val granted = client.permissionController.getGrantedPermissions()
            bodyTemperaturePermission in granted || basalTemperaturePermission in granted
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            false
        }
    }

    suspend fun syncTemperatures(
        context: Context,
        temperatureDao: TemperatureDao,
        daysBack: Long = 30
    ): HealthSyncResult {
        if (!isAvailable(context)) {
            return HealthSyncResult(
                statusMessage = "Health Connect jest niedostępny na tym urządzeniu.",
                hasPermissions = false
            )
        }

        return try {
            val client = HealthConnectClient.getOrCreate(context)
            val granted = client.permissionController.getGrantedPermissions()

            if (bodyTemperaturePermission !in granted && basalTemperaturePermission !in granted) {
                return HealthSyncResult(
                    statusMessage = "Brak uprawnień do odczytu temperatury w Health Connect.",
                    hasPermissions = false
                )
            }

            val range = TimeRangeFilter.after(Instant.now().minus(daysBack, ChronoUnit.DAYS))
            val readings = mutableListOf<HealthTempReading>()

            // Najpierw BBT (ma wyższy priorytet, jeśli istnieje pomiar o tym samym czasie).
            if (basalTemperaturePermission in granted) {
                var pageToken: String? = null
                do {
                    val response = client.readRecords(
                        ReadRecordsRequest(
                            recordType = BasalBodyTemperatureRecord::class,
                            timeRangeFilter = range,
                            pageToken = pageToken
                        )
                    )
                    readings += response.records.map {
                        HealthTempReading(
                            celsius = it.temperature.inCelsius,
                            time = it.time,
                            sourcePackage = it.metadata.dataOrigin.packageName,
                            typeLabel = "Podstawowa temperatura ciała (BBT)"
                        )
                    }
                    pageToken = response.pageToken
                } while (pageToken != null)
            }

            if (bodyTemperaturePermission in granted) {
                var pageToken: String? = null
                do {
                    val response = client.readRecords(
                        ReadRecordsRequest(
                            recordType = BodyTemperatureRecord::class,
                            timeRangeFilter = range,
                            pageToken = pageToken
                        )
                    )
                    readings += response.records.map {
                        HealthTempReading(
                            celsius = it.temperature.inCelsius,
                            time = it.time,
                            sourcePackage = it.metadata.dataOrigin.packageName,
                            typeLabel = "Temperatura ciała"
                        )
                    }
                    pageToken = response.pageToken
                } while (pageToken != null)
            }

            val validReadings = readings.filter {
                it.celsius.isFinite() && it.celsius in 30.0..45.0
            }

            if (validReadings.isEmpty()) {
                val msg = buildString {
                    appendLine("Brak pomiarów temperatury z ostatnich $daysBack dni.")
                    if (bodyTemperaturePermission !in granted) {
                        append("Uwaga: brak uprawnienia Temperatura ciała (READ_BODY_TEMPERATURE).")
                    }
                }
                return HealthSyncResult(
                    statusMessage = msg.trim(),
                    totalFound = 0,
                    newlyImported = 0,
                    hasPermissions = true
                )
            }

            // Zapisujemy tylko pomiary, których jeszcze nie ma w bazie Room (porównanie po czasie pomiaru).
            val existingTimestamps = temperatureDao.getAll()
                .map { it.measuredAt }
                .toMutableSet()

            var newlyImported = 0
            for (reading in validReadings) {
                val timestamp = reading.time.toEpochMilli()
                if (existingTimestamps.add(timestamp)) {
                    temperatureDao.insert(
                        TemperatureEntry(
                            measuredAt = timestamp,
                            temperatureCelsius = reading.celsius,
                            source = "HEALTH_CONNECT"
                        )
                    )
                    newlyImported++
                }
            }

            val latest = validReadings.maxBy { it.time }
            val formattedDate = latest.time
                .atZone(ZoneId.systemDefault())
                .format(dateTimeFormat)
            val formattedTemp = String.format(polishLocale, "%.2f", latest.celsius)

            val summary = buildString {
                appendLine("Połączono z Health Connect.")
                appendLine("Rekordy (ostatnie $daysBack dni): ${validReadings.size} (nowych: $newlyImported)")
                appendLine("Ostatnia temperatura: $formattedTemp °C")
                appendLine("Typ: ${latest.typeLabel}")
                appendLine("Data: $formattedDate")
                append("Źródło: ${latest.sourcePackage}")
            }

            HealthSyncResult(
                statusMessage = summary,
                totalFound = validReadings.size,
                newlyImported = newlyImported,
                hasPermissions = true
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            HealthSyncResult(
                statusMessage = "Błąd odczytu z Health Connect: ${e.localizedMessage}",
                hasPermissions = true
            )
        }
    }
}

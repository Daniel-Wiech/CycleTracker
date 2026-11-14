
package com.wat.cycletracker.data

import android.content.Context
import java.time.LocalDate
import java.time.LocalTime
import java.time.ZoneId

data class ImportResult(
    val periodsAdded: Int,
    val temperaturesAdded: Int
)

object TestDataImporter {

    private val testPeriods = listOf(
        "2025-10-01" to "2025-10-05",
        "2025-10-30" to "2025-11-03",
        "2025-11-28" to "2025-12-02",
        "2025-12-29" to "2026-01-02",
        "2026-01-27" to "2026-01-31",
        "2026-02-26" to "2026-03-02",
        "2026-03-28" to "2026-04-01",
        "2026-04-27" to "2026-05-01",
        "2026-05-26" to "2026-05-30",
        "2026-06-25" to "2026-06-29",
        "2026-07-24" to "2026-07-28",
        "2026-08-23" to "2026-08-27",
        "2026-09-21" to "2026-09-25",
        "2026-10-21" to "2026-10-25",
        "2026-11-10" to "2026-11-14"
    )

    private val testTemperatures = listOf(
        "2026-10-24" to 36.72,
        "2026-10-25" to 36.69,
        "2026-10-26" to 36.73,
        "2026-10-27" to 36.65,
        "2026-10-28" to 36.48,
        "2026-10-29" to 36.44,
        "2026-10-30" to 36.41,
        "2026-10-31" to 36.43,
        "2026-11-01" to 36.38,
        "2026-11-02" to 36.42,
        "2026-11-03" to 36.36,
        "2026-11-04" to 36.40,
        "2026-11-05" to 36.43,
        "2026-11-06" to 36.57,
        "2026-11-07" to 36.68,
        "2026-11-08" to 36.73,
        "2026-11-09" to 36.71,
        "2026-11-10" to 36.49,
        "2026-11-11" to 36.42,
        "2026-11-12" to 36.39,
        "2026-11-13" to 36.44,
        "2026-11-14" to 36.41
    )

    private fun toMillis(
        date: String,
        hour: Int = 0
    ): Long {

        return LocalDate.parse(date)
            .atTime(LocalTime.of(hour, 0))
            .atZone(ZoneId.systemDefault())
            .toInstant()
            .toEpochMilli()
    }

    suspend fun import(
        context: Context
    ): ImportResult {

        val database = DatabaseProvider.getDatabase(context)

        val periodDao = database.periodDao()
        val temperatureDao = database.temperatureDao()

        val existingPeriods = periodDao.getAll()
        val existingTemperatures = temperatureDao.getAll()

        var periodsAdded = 0
        var temperaturesAdded = 0

        for ((start, end) in testPeriods) {

            val startMillis = toMillis(start)
            val endMillis = toMillis(end)

            val exists = existingPeriods.any {
                it.startDate == startMillis
            }

            if (!exists) {
                periodDao.insert(
                    PeriodEntry(
                        startDate = startMillis,
                        endDate = endMillis,
                        notes = "DANE TESTOWE"
                    )
                )

                periodsAdded++
            }
        }

        for ((date, temperature) in testTemperatures) {

            val timestamp = toMillis(date, hour = 7)

            // Nie tworzymy drugiego pomiaru
            // o identycznym znaczniku czasu.
            val exists = existingTemperatures.any {
                it.measuredAt == timestamp
            }

            if (!exists) {
                temperatureDao.insert(
                    TemperatureEntry(
                        measuredAt = timestamp,
                        temperatureCelsius = temperature,
                        source = "TEST"
                    )
                )

                temperaturesAdded++
            }
        }

        return ImportResult(
            periodsAdded = periodsAdded,
            temperaturesAdded = temperaturesAdded
        )
    }
}

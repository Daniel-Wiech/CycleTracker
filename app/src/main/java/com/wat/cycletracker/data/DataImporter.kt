package com.wat.cycletracker.data

import android.content.Context
import java.time.LocalDate
import java.time.LocalTime
import java.time.ZoneId

data class ImportResult(
    val periodsAdded: Int,
    val temperaturesAdded: Int = 0
)

data class Data(
    val note: String,
    val periods: List<Pair<String, String>>
)

object TestDataImporter {


    const val TEST_NOTE = "DANE TESTOWE"

    // Okresy miesiączek zaimportowane z pliku kalendarz.xlsx (grudzień 2025 – listopad 2026)
    private val testPeriods = listOf(
        "2025-12-28" to "2026-01-02",
        "2026-01-22" to "2026-01-27",
        "2026-02-19" to "2026-02-24",
        "2026-03-21" to "2026-03-26",
        "2026-04-14" to "2026-04-19",
        "2026-05-14" to "2026-05-19",
        "2026-06-08" to "2026-06-13",
        "2026-07-06" to "2026-07-11",
        "2026-07-30" to "2026-08-04",
        "2026-08-25" to "2026-08-30",
        "2026-09-19" to "2026-09-25",
        "2026-10-17" to "2026-10-22",
        "2026-11-11" to "2026-11-16"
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

        // Zastępujemy ewentualne stare wpisy demonstracyjne, nie ruszając ręcznych wpisów użytkowniczki.
        periodDao.deleteByNotes(TEST_NOTE)
        val existingPeriods = periodDao.getAll()

        var periodsAdded = 0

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
                        notes = TEST_NOTE
                    )
                )
                periodsAdded++
            }
        }

        return ImportResult(
            periodsAdded = periodsAdded,
            temperaturesAdded = 0
        )
    }
}

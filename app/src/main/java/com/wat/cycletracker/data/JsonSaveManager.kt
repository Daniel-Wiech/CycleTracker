package com.wat.cycletracker.data

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

data class BackupImportResult (
    val periodsAdded: Int,
    val temperaturesAdded: Int
)

object JsonSaveManager {
    private const val SCHEMA_VERSION = 1

    suspend fun exportToJson(
        context: Context,
        uri: Uri
    ): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val db = DatabaseProvider.getDatabase(context)
            val periods = db.periodDao().getAll()
            val temperatures = db.temperatureDao().getAll()

            val periodsArray = JSONArray().apply {
                for (p in periods) {
                    put(
                        JSONObject().apply {
                            put("startDate", p.startDate)
                            put("endDate", p.endDate)
                            put("notes", p.notes ?: "")
                        }
                    )
                }
            }

            val tempsArray = JSONArray().apply {
                for (t in temperatures) {
                    put(
                        JSONObject().apply {
                            put("measuredAt", t.measuredAt)
                            put("temperatureCelsius", t.temperatureCelsius)
                            put("source", t.source)
                        }
                    )
                }
            }

            val root = JSONObject().apply {
                put("schemaVersion", SCHEMA_VERSION)
                put("exportedAt", System.currentTimeMillis())
                put("periods", periodsArray)
                put("temperatures", tempsArray)
            }

            context.contentResolver.openOutputStream(uri)?.use { stream ->
                stream.bufferedWriter(Charsets.UTF_8).use { writer ->
                    writer.write(root.toString(2)) // ładne formatowanie (wcięcia)
                }
            } ?: error("Nie udało się otworzyć strumienia do zapisu.")
        }
    }

    suspend fun importFromJson(
        context: Context,
        uri: Uri
    ): Result<BackupImportResult> = withContext(Dispatchers.IO) {
        runCatching {
            val jsonString = context.contentResolver.openInputStream(uri)?.use { stream ->
                stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            } ?: error("Nie udało się otworzyć pliku JSON.")

            val root = JSONObject(jsonString)
            val db = DatabaseProvider.getDatabase(context)
            val periodDao = db.periodDao()
            val tempDao = db.temperatureDao()

            val existingPeriodStarts = periodDao.getAll().map { it.startDate }.toMutableSet()
            val existingTempTimes = tempDao.getAll().map { it.measuredAt }.toMutableSet()

            var periodsAdded = 0
            val periodsArray = root.optJSONArray("periods") ?: JSONArray()
            for (i in 0 until periodsArray.length()) {
                val item = periodsArray.getJSONObject(i)
                val startDate = item.getLong("startDate")
                val endDate = item.getLong("endDate")
                val notes = item.optString("notes", "")

                if (existingPeriodStarts.add(startDate)) {
                    periodDao.insert(
                        PeriodEntry(
                            startDate = startDate,
                            endDate = endDate,
                            notes = notes
                        )
                    )
                    periodsAdded++
                }
            }

            var tempsAdded = 0
            val tempsArray = root.optJSONArray("temperatures") ?: JSONArray()
            for (i in 0 until tempsArray.length()) {
                val item = tempsArray.getJSONObject(i)
                val measuredAt = item.getLong("measuredAt")
                val temp = item.getDouble("temperatureCelsius")
                val source = item.optString("source", "MANUAL")

                if (existingTempTimes.add(measuredAt)) {
                    tempDao.insert(
                        TemperatureEntry(
                            measuredAt = measuredAt,
                            temperatureCelsius = temp,
                            source = source
                        )
                    )
                    tempsAdded++
                }
            }

            BackupImportResult(
                periodsAdded = periodsAdded,
                temperaturesAdded = tempsAdded
            )
        }
    }
}
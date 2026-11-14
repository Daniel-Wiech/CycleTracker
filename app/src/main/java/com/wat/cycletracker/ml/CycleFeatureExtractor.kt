package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.temporal.ChronoUnit

data class CycleTrainingSample(
    val features: DoubleArray,
    val actualCycleLength: Double,
    val cycleStart: LocalDate,
    val predictionDay: Int
)

class CycleFeatureExtractor {

    companion object {
        const val FEATURE_COUNT = 8

        private val TRAINING_DAYS =
            listOf(7, 14, 21, 28, 35)
    }

    private fun toDate(timestamp: Long): LocalDate {
        return Instant.ofEpochMilli(timestamp)
            .atZone(ZoneId.systemDefault())
            .toLocalDate()
    }

    private fun cycleLength(
        start: LocalDate,
        nextStart: LocalDate
    ): Long {
        return ChronoUnit.DAYS.between(
            start,
            nextStart
        )
    }

    private fun getPeriodStarts(
        periods: List<PeriodEntry>
    ): List<LocalDate> {

        return periods
            .map { toDate(it.startDate) }
            .distinct()
            .sorted()
    }

    private fun getTemperatureForDay(
        temperatures: List<TemperatureEntry>,
        date: LocalDate
    ): Double? {

        // Jeżeli jest kilka pomiarów jednego dnia,
        // wybieramy najwcześniejszy.
        return temperatures
            .filter { toDate(it.measuredAt) == date }
            .filter {
                it.temperatureCelsius.isFinite() &&
                        it.temperatureCelsius in 34.0..40.0
            }
            .minByOrNull { it.measuredAt }
            ?.temperatureCelsius
    }

    private fun averageTemperature(
        temperatures: List<TemperatureEntry>,
        start: LocalDate,
        end: LocalDate
    ): Double? {

        if (end.isBefore(start)) {
            return null
        }

        val values = mutableListOf<Double>()

        var current = start

        while (!current.isAfter(end)) {

            val temperature = getTemperatureForDay(
                temperatures,
                current
            )

            if (temperature != null) {
                values.add(temperature)
            }

            current = current.plusDays(1)
        }

        // Wymagamy minimum dwóch pomiarów
        return if (values.size >= 2) {
            values.average()
        } else {
            null
        }
    }

    private fun buildFeatures(
        previousLengths: List<Long>,
        cycleStart: LocalDate,
        predictionDay: Int,
        temperatures: List<TemperatureEntry>
    ): DoubleArray {

        require(previousLengths.size == 3) {
            "Wymagane są trzy poprzednie cykle."
        }

        require(predictionDay >= 1) {
            "Dzień cyklu musi być dodatni."
        }

        val predictionDate = cycleStart.plusDays(
            (predictionDay - 1).toLong()
        )

        // Początkowa temperatura odniesienia:
        // pomiary z dni 1-7, dostępne do chwili prognozy.
        val baselineEnd = minOf(
            cycleStart.plusDays(6),
            predictionDate
        )

        val baseline = averageTemperature(
            temperatures,
            cycleStart,
            baselineEnd
        )

        // Średnia z ostatnich 3 dni
        val recentStart = maxOf(
            cycleStart,
            predictionDate.minusDays(2)
        )

        val recent = averageTemperature(
            temperatures,
            recentStart,
            predictionDate
        )

        // Centrowanie temperatury wokół 36.5°C
        val recentCentered = if (recent != null) {
            recent - 36.5
        } else {
            0.0
        }

        val temperatureDifference =
            if (recent != null && baseline != null) {
                recent - baseline
            } else {
                0.0
            }

        return doubleArrayOf(
            previousLengths[0] / 30.0,
            previousLengths[1] / 30.0,
            previousLengths[2] / 30.0,
            predictionDay / 30.0,
            recentCentered,
            temperatureDifference,
            if (recent != null) 1.0 else 0.0,
            if (baseline != null) 1.0 else 0.0
        )
    }

    // ========================================
    // PRZYGOTOWANIE PRZYKŁADÓW TRENINGOWYCH
    // ========================================

    fun createTrainingSamples(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): List<CycleTrainingSample> {

        val starts = getPeriodStarts(periods)

        val samples = mutableListOf<CycleTrainingSample>()

        // Trzy poprzednie długości wymagają
        // co najmniej czterech początków miesiączek,
        // a kolejny początek służy jako etykieta.
        if (starts.size < 5) {
            return emptyList()
        }

        for (i in 3 until starts.lastIndex) {

            val cycleStart = starts[i]
            val nextStart = starts[i + 1]

            val actualLength = cycleLength(
                cycleStart,
                nextStart
            )

            val previousLengths = listOf(
                cycleLength(starts[i - 3], starts[i - 2]),
                cycleLength(starts[i - 2], starts[i - 1]),
                cycleLength(starts[i - 1], starts[i])
            )

            // Odrzucamy nieprawdopodobne odstępy,
            // np. gdy pominięto miesiączkę w historii.
            if (
                actualLength !in 15L..60L ||
                previousLengths.any { it !in 15L..60L }
            ) {
                continue
            }

            for (day in TRAINING_DAYS) {

                // Prognoza musi powstać przed
                // rzeczywistym początkiem następnej miesiączki.
                if (day >= actualLength) {
                    continue
                }

                val features = buildFeatures(
                    previousLengths = previousLengths,
                    cycleStart = cycleStart,
                    predictionDay = day,
                    temperatures = temperatures
                )

                samples.add(
                    CycleTrainingSample(
                        features = features,
                        actualCycleLength = actualLength.toDouble(),
                        cycleStart = cycleStart,
                        predictionDay = day
                    )
                )
            }
        }

        return samples
    }

    // ========================================
    // DANE DO PROGNOZY AKTUALNEGO CYKLU
    // ========================================

    fun createCurrentFeatures(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>,
        today: LocalDate = LocalDate.now()
    ): DoubleArray? {

        val starts = getPeriodStarts(periods)
            .filter { !it.isAfter(today) }

        if (starts.size < 4) {
            return null
        }

        val cycleStart = starts.last()

        val previousLengths = listOf(
            cycleLength(starts[starts.size - 4], starts[starts.size - 3]),
            cycleLength(starts[starts.size - 3], starts[starts.size - 2]),
            cycleLength(starts[starts.size - 2], starts[starts.size - 1])
        )

        if (previousLengths.any { it !in 15L..60L }) {
            return null
        }

        val currentDay = (
                ChronoUnit.DAYS.between(
                    cycleStart,
                    today
                ) + 1
                ).toInt()

        if (currentDay !in 1..60) {
            return null
        }

        return buildFeatures(
            previousLengths = previousLengths,
            cycleStart = cycleStart,
            predictionDay = currentDay,
            temperatures = temperatures
        )
    }
}

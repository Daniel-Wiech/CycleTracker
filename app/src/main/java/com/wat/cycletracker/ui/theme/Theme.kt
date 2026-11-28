package com.wat.cycletracker.ui.theme

import android.app.Activity
import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalContext

private val DarkColorScheme = darkColorScheme(
    primary = RoseDarkPrimary,
    onPrimary = RoseDarkOnPrimary,
    primaryContainer = RoseDarkPrimaryContainer,
    onPrimaryContainer = RoseDarkOnPrimaryContainer,
    secondary = RoseDarkSecondary,
    onSecondary = RoseDarkOnSecondary,
    secondaryContainer = RoseDarkSecondaryContainer,
    onSecondaryContainer = RoseDarkOnSecondaryContainer,
    tertiary = RoseDarkTertiary,
    onTertiary = RoseDarkOnTertiary,
    tertiaryContainer = RoseDarkTertiaryContainer,
    onTertiaryContainer = RoseDarkOnTertiaryContainer,
    background = RoseDarkBackground,
    onBackground = RoseDarkOnBackground,
    surface = RoseDarkSurface,
    onSurface = RoseDarkOnSurface,
    surfaceVariant = RoseDarkSurfaceVariant,
    onSurfaceVariant = RoseDarkOnSurfaceVariant,
    surfaceContainerLowest = RoseDarkSurfaceContainerLowest,
    surfaceContainerLow = RoseDarkSurfaceContainerLow,
    surfaceContainer = RoseDarkSurfaceContainer,
    surfaceContainerHigh = RoseDarkSurfaceContainerHigh,
    surfaceContainerHighest = RoseDarkSurfaceContainerHighest,
    outline = RoseDarkOutline,
    outlineVariant = RoseDarkOutlineVariant
)

private val LightColorScheme = lightColorScheme(
    primary = Purple40,
    secondary = PurpleGrey40,
    tertiary = Pink40

    /* Other default colors to override
    background = Color(0xFFFFFBFE),
    surface = Color(0xFFFFFBFE),
    onPrimary = Color.White,
    onSecondary = Color.White,
    onTertiary = Color.White,
    onBackground = Color(0xFF1C1B1F),
    onSurface = Color(0xFF1C1B1F),
    */
)

@Composable
fun CycleTrackerTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    // Dynamic color is available on Android 12+
    dynamicColor: Boolean = true,
    content: @Composable () -> Unit
) {
    val colorScheme = when {
        !darkTheme && dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            val context = LocalContext.current
            dynamicLightColorScheme(context)
        }

        darkTheme -> DarkColorScheme
        else -> LightColorScheme
    }

    MaterialTheme(
        colorScheme = colorScheme,
        typography = Typography,
        content = content
    )
}
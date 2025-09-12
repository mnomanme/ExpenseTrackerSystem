// Entry point with a light Material 3 theme setup.
// The theme is defined programmatically to avoid a large theme file and
// to make it easy to tweak shapes/colors in one place.
import 'package:flutter/material.dart';

import 'screens/home_screen.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF6750A4); // modern violet (M3 baseline)
    final light = ColorScheme.fromSeed(seedColor: seed, brightness: Brightness.light);
    final dark = ColorScheme.fromSeed(seedColor: seed, brightness: Brightness.dark);

    // Helper for consistent rounded corners across components
    RoundedRectangleBorder rounded([double r = 16]) => RoundedRectangleBorder(borderRadius: BorderRadius.circular(r));

    ThemeData themed(ColorScheme cs) => ThemeData(
          colorScheme: cs,
          useMaterial3: true,
          visualDensity: VisualDensity.adaptivePlatformDensity,
          appBarTheme: AppBarTheme(
            backgroundColor: cs.surface,
            foregroundColor: cs.onSurface,
            centerTitle: true,
            elevation: 0,
          ),
          cardTheme: CardThemeData(
            color: cs.surface,
            elevation: 0,
            margin: const EdgeInsets.all(8),
            shape: rounded(16),
          ),
          chipTheme: ChipThemeData(
            color: WidgetStatePropertyAll(cs.secondaryContainer),
            labelStyle: TextStyle(color: cs.onSecondaryContainer),
            shape: rounded(24),
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
          ),
          listTileTheme: ListTileThemeData(iconColor: cs.onSurfaceVariant),
          dialogTheme: DialogThemeData(shape: rounded(20)),
          snackBarTheme: SnackBarThemeData(
            backgroundColor: cs.inverseSurface,
            contentTextStyle: TextStyle(color: cs.onInverseSurface),
            actionTextColor: cs.inversePrimary,
            behavior: SnackBarBehavior.floating,
          ),
          inputDecorationTheme: InputDecorationTheme(
            filled: true,
            fillColor: cs.surfaceContainerHighest,
            border: OutlineInputBorder(borderRadius: BorderRadius.circular(14)),
            enabledBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: BorderSide(color: cs.outlineVariant),
            ),
            focusedBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: BorderSide(color: cs.primary, width: 1.5),
            ),
          ),
          floatingActionButtonTheme: FloatingActionButtonThemeData(
            backgroundColor: cs.primaryContainer,
            foregroundColor: cs.onPrimaryContainer,
            shape: rounded(16),
          ),
          filledButtonTheme: FilledButtonThemeData(
            style: ButtonStyle(shape: WidgetStatePropertyAll(rounded(14))),
          ),
          elevatedButtonTheme: ElevatedButtonThemeData(
            style: ButtonStyle(shape: WidgetStatePropertyAll(rounded(14))),
          ),
          outlinedButtonTheme: OutlinedButtonThemeData(
            style: ButtonStyle(shape: WidgetStatePropertyAll(rounded(14))),
          ),
        );

    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Receipt Reader',
      theme: themed(light),
      darkTheme: themed(dark),
      themeMode: ThemeMode.system,
      home: const HomeScreen(),
    );
  }
}

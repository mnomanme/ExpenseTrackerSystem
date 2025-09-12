// Insights screen: simple monthly pie and breakdown by category.
//
// Notes:
// - Month navigation updates an in-memory filter; data is fetched from the
//   local DB on refresh.
// - The pie chart is purely illustrative; numbers are shown precisely in the list.
import 'package:fl_chart/fl_chart.dart';
import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../models/expense.dart';
import '../services/db.dart';

class InsightsScreen extends StatefulWidget {
  const InsightsScreen({super.key});

  @override
  State<InsightsScreen> createState() => _InsightsScreenState();
}

class _InsightsScreenState extends State<InsightsScreen> {
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  List<ExpenseEntity> _all = [];
  final _currency = NumberFormat.simpleCurrency();

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final list = await ExpenseDb.instance.all();
    if (!mounted) return;
    setState(() => _all = list);
  }

  void _shiftMonth(int delta) {
    final m = DateTime(_month.year, _month.month + delta, 1);
    setState(() => _month = m);
  }

  Map<String, double> _monthlyByCategory(DateTime month) {
    final start = DateTime(month.year, month.month, 1);
    final end = DateTime(month.year, month.month + 1, 1);
    final map = <String, double>{};
    for (final e in _all) {
      if (e.date.isAfter(start.subtract(const Duration(milliseconds: 1))) && e.date.isBefore(end)) {
        map.update(e.category, (v) => v + e.amount, ifAbsent: () => e.amount);
      }
    }
    return map;
  }

  List<Color> _palette(ColorScheme cs) => [
        cs.primary,
        cs.secondary,
        cs.tertiary,
        cs.error,
        cs.primaryContainer,
        cs.secondaryContainer,
        cs.tertiaryContainer,
        cs.errorContainer,
        cs.inversePrimary,
        cs.outline,
      ].map((c) => c).toList();

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final monthLabel = DateFormat('MMMM yyyy').format(_month);
    final data = _monthlyByCategory(_month);
    final total = data.values.fold<double>(0, (s, v) => s + v);
    final entries = data.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
    final colors = _palette(cs);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Insights'),
        actions: [
          IconButton(onPressed: _load, icon: const Icon(Icons.refresh)),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _load,
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
          children: [
            Row(
              children: [
                IconButton(
                  tooltip: 'Previous month',
                  onPressed: () => _shiftMonth(-1),
                  icon: const Icon(Icons.chevron_left),
                ),
                Expanded(
                  child: Center(
                    child: Text(
                      monthLabel,
                      style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
                    ),
                  ),
                ),
                IconButton(
                  tooltip: 'Next month',
                  onPressed: () => _shiftMonth(1),
                  icon: const Icon(Icons.chevron_right),
                ),
              ],
            ),
            const SizedBox(height: 8),
            if (total == 0) ...[
              const SizedBox(height: 40),
              const Icon(Icons.pie_chart_outline, size: 64, color: Colors.grey),
              const SizedBox(height: 12),
              const Center(child: Text('No expenses for this month')),
            ] else ...[
              Card(
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                child: Padding(
                  padding: const EdgeInsets.all(16.0),
                  child: SizedBox(
                    height: 260,
                    child: PieChart(
                      PieChartData(
                        centerSpaceRadius: 48,
                        sectionsSpace: 2,
                        sections: [
                          for (int i = 0; i < entries.length; i++)
                            PieChartSectionData(
                              value: entries[i].value,
                              color: colors[i % colors.length],
                              title: '${((entries[i].value / total) * 100).toStringAsFixed(0)}%',
                              titleStyle: TextStyle(
                                color: cs.onPrimary,
                                fontWeight: FontWeight.bold,
                                fontSize: 12,
                              ),
                              radius: 90,
                            ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Card(
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                child: Padding(
                  padding: const EdgeInsets.all(12.0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          const Expanded(
                            child: Text('By category', style: TextStyle(fontWeight: FontWeight.w700)),
                          ),
                          Chip(
                            label: Text('Total: ${_currency.format(total)}'),
                            visualDensity: VisualDensity.compact,
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      for (int i = 0; i < entries.length; i++)
                        ListTile(
                          dense: true,
                          contentPadding: const EdgeInsets.symmetric(horizontal: 8),
                          leading: CircleAvatar(
                            backgroundColor: colors[i % colors.length],
                            foregroundColor: Colors.white,
                            child: Text(entries[i].key.isNotEmpty ? entries[i].key[0].toUpperCase() : '?'),
                          ),
                          title: Text(entries[i].key),
                          subtitle: LinearProgressIndicator(
                            value: entries[i].value / total,
                            minHeight: 6,
                            backgroundColor: cs.surfaceContainerHighest,
                            color: colors[i % colors.length],
                          ),
                          trailing: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            crossAxisAlignment: CrossAxisAlignment.end,
                            children: [
                              Text(_currency.format(entries[i].value), style: const TextStyle(fontWeight: FontWeight.w600)),
                              Text('${((entries[i].value / total) * 100).toStringAsFixed(1)}%'),
                            ],
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            ]
          ],
        ),
      ),
    );
  }
}

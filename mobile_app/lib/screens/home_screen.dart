// Home screen: shows saved expenses grouped by day and entry actions.
//
// Key behaviors:
// - Pull-to-refresh fetches from the local DB
// - Swipe-to-delete with UNDO via SnackBar
// - Groups expenses by date for a compact overview
import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../models/expense.dart';
import '../services/db.dart';
import '../widgets/add_expense_fab.dart';
import 'insights_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  List<ExpenseEntity> _expenses = [];
  final NumberFormat _currency = NumberFormat.simpleCurrency();

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final list = await ExpenseDb.instance.all();
    setState(() => _expenses = list);
  }

  Future<void> _deleteWithUndo(ExpenseEntity e) async {
    if (e.id == null) return;
    final removed = e;
    final idx = _expenses.indexWhere((x) => x.id == e.id);
    await ExpenseDb.instance.delete(e.id!);
    if (!mounted) return;
    setState(() {
      if (idx >= 0) _expenses.removeAt(idx);
    });
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        // Provide a clear affordance to undo the deletion
        content: Text('Deleted "${e.description}"'),
        action: SnackBarAction(
          label: 'UNDO',
          onPressed: () async {
            // Re-create the row with a fresh timestamp so it sorts to “today”
            await ExpenseDb.instance.insert(
              removed.copyWith(id: null, date: DateTime.now()),
            );
            final refreshed = await ExpenseDb.instance.all();
            if (!mounted) return;
            setState(() => _expenses = refreshed);
          },
        ),
      ),
    );
  }

  Map<String, List<ExpenseEntity>> _groupByDate(List<ExpenseEntity> items) {
    final map = <String, List<ExpenseEntity>>{};
    final fmt = DateFormat('yyyy-MM-dd');
    for (final e in items) {
      final k = fmt.format(e.date);
      map.putIfAbsent(k, () => []).add(e);
    }
    return map;
  }

  String _friendlyDate(DateTime dt) {
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final date = DateTime(dt.year, dt.month, dt.day);
    final diff = date.difference(today).inDays;
    if (diff == 0) return 'Today';
    if (diff == -1) return 'Yesterday';
    return DateFormat('EEE, MMM d').format(dt);
  }

  IconData _categoryIcon(String category) {
    switch (category.toLowerCase()) {
      case 'groceries':
        return Icons.shopping_basket_outlined;
      case 'dining':
        return Icons.restaurant_outlined;
      case 'transport':
        return Icons.directions_bus_outlined;
      case 'household':
        return Icons.home_outlined;
      case 'miscellaneous':
        return Icons.category_outlined;
      default:
        return Icons.receipt_long_outlined;
    }
  }

  @override
  Widget build(BuildContext context) {
    final grouped = _groupByDate(_expenses);
    final dates = grouped.keys.toList()..sort((a, b) => b.compareTo(a));

    return Scaffold(
      appBar: AppBar(
        title: const Text('Expenses'),
        actions: [
          IconButton(
            tooltip: 'Insights',
            icon: const Icon(Icons.pie_chart_outline),
            onPressed: () => Navigator.of(context).push(
              MaterialPageRoute(builder: (_) => const InsightsScreen()),
            ),
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _load,
        child: _expenses.isEmpty
            ? ListView(
                physics: const AlwaysScrollableScrollPhysics(),
                padding: const EdgeInsets.symmetric(vertical: 80),
                children: const [
                  Icon(Icons.receipt_long_outlined, size: 64, color: Colors.grey),
                  SizedBox(height: 16),
                  Center(
                    child: Text(
                      'No expenses yet',
                      style: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
                    ),
                  ),
                  SizedBox(height: 6),
                  Center(
                    child: Text('Pull to refresh or tap + to add'),
                  ),
                ],
              )
            : ListView.builder(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                itemCount: dates.length,
                itemBuilder: (context, index) {
                  final d = dates[index];
                  final items = grouped[d]!;
                  final total = items.fold<double>(0, (s, e) => s + e.amount);
                  final friendly = _friendlyDate(items.first.date);
                  return Card(
                    margin: const EdgeInsets.symmetric(vertical: 6),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                    child: ExpansionTile(
                      title: Row(
                        children: [
                          Expanded(
                            child: Text(
                              friendly,
                              style: const TextStyle(fontWeight: FontWeight.w600),
                            ),
                          ),
                          Chip(
                            label: Text(_currency.format(total)),
                            visualDensity: VisualDensity.compact,
                          ),
                        ],
                      ),
                      // Expand latest groups by default for convenience
                      initiallyExpanded: true,
                      childrenPadding: const EdgeInsets.fromLTRB(8, 0, 8, 12),
                      children: [
                        for (final e in items)
                          Padding(
                            padding: const EdgeInsets.symmetric(vertical: 6),
                            child: Dismissible(
                              key: ValueKey(e.id ?? '${e.description}-${e.date.millisecondsSinceEpoch}'),
                              direction: DismissDirection.endToStart,
                              background: Container(color: Colors.transparent),
                              secondaryBackground: Container(
                                decoration: BoxDecoration(
                                  color: Colors.red,
                                  borderRadius: BorderRadius.circular(12),
                                ),
                                alignment: Alignment.centerRight,
                                padding: const EdgeInsets.symmetric(horizontal: 16),
                                child: const Icon(Icons.delete, color: Colors.white),
                              ),
                              onDismissed: (_) => _deleteWithUndo(e),
                              child: Container(
                                decoration: BoxDecoration(
                                  color: Theme.of(context).colorScheme.surfaceContainerHighest,
                                  borderRadius: BorderRadius.circular(12),
                                ),
                                child: ListTile(
                                  contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                                  leading: CircleAvatar(
                                    backgroundColor: Theme.of(context).colorScheme.primaryContainer,
                                    foregroundColor: Theme.of(context).colorScheme.onPrimaryContainer,
                                    child: Icon(_categoryIcon(e.category)),
                                  ),
                                  title: Text(e.description, maxLines: 1, overflow: TextOverflow.ellipsis),
                                  subtitle: Text(e.category),
                                  trailing: Text(
                                    _currency.format(e.amount),
                                    style: TextStyle(
                                      fontWeight: FontWeight.w700,
                                      color: Theme.of(context).colorScheme.primary,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          )
                      ],
                    ),
                  );
                },
              ),
      ),
      floatingActionButton: AddExpenseFab(onSaved: _load),
    );
  }
}

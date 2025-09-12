// Dialog prompting the user to confirm and categorize detected line items.
//
// UX notes:
// - Category defaults to the top suggestion when present
// - Shows a running total as a Chip in the title area
// - Uses a compact Dropdown per row for quick adjustments
import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../models/expense.dart';
import '../services/db.dart';

class ConfirmDialog extends StatefulWidget {
  final List<LineItemModel> items;
  const ConfirmDialog({super.key, required this.items});

  @override
  State<ConfirmDialog> createState() => _ConfirmDialogState();
}

class _ConfirmDialogState extends State<ConfirmDialog> {
  late List<String> _selectedCategory;
  late List<bool> _include;
  bool _saving = false;
  final NumberFormat _currency = NumberFormat.simpleCurrency();

  @override
  void initState() {
    super.initState();
    _selectedCategory = widget.items
        .map((e) => e.categorySuggestions.isNotEmpty ? e.categorySuggestions.first.category : 'Miscellaneous')
        .toList();
    _include = List<bool>.filled(widget.items.length, true);
  }

  Future<void> _save() async {
    setState(() => _saving = true);
    for (int i = 0; i < widget.items.length; i++) {
      if (!_include[i]) continue; // skip excluded rows
      final it = widget.items[i];
      await ExpenseDb.instance.insert(ExpenseEntity(
        date: DateTime.now(),
        category: _selectedCategory[i],
        amount: it.amount,
        description: it.raw,
      ));
    }
    if (mounted) Navigator.pop(context, true);
  }

  @override
  Widget build(BuildContext context) {
    final total = List.generate(widget.items.length, (i) => i)
        .where((i) => _include[i])
        .fold<double>(0, (s, i) => s + widget.items[i].amount);
    return AlertDialog(
      title: const Text('Confirm expenses'),
      contentPadding: const EdgeInsets.fromLTRB(24, 12, 24, 0),
      actionsPadding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
      scrollable: true,
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 480),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Align(
              alignment: Alignment.centerLeft,
              child: Chip(
                avatar: const Icon(Icons.summarize, size: 18),
                label: Text('Total: ${_currency.format(total)}'),
                visualDensity: VisualDensity.compact,
              ),
            ),
            const SizedBox(height: 8),
            // Replaced ListView with Column to avoid nested scrollables inside AlertDialog when scrollable: true
            for (int index = 0; index < widget.items.length; index++) ...[
              _ExpenseRow(
                item: widget.items[index],
                value: _selectedCategory[index],
                onChanged: _saving
                    ? null
                    : (v) => setState(() => _selectedCategory[index] = v ?? _selectedCategory[index]),
                currency: _currency,
                included: _include[index],
                onIncludeChanged: _saving ? null : (v) => setState(() => _include[index] = v),
              ),
              if (index != widget.items.length - 1) const SizedBox(height: 8),
            ],
          ],
        ),
      ),
      actions: [
        TextButton(onPressed: _saving ? null : () => Navigator.pop(context, false), child: const Text('Cancel')),
        FilledButton.icon(
          onPressed: _saving ? null : _save,
          icon: _saving
              ? const SizedBox(height: 18, width: 18, child: CircularProgressIndicator(strokeWidth: 2))
              : const Icon(Icons.check),
          label: const Text('Save'),
        ),
      ],
    );
  }
}

class _ExpenseRow extends StatelessWidget {
  const _ExpenseRow({
    Key? key,
    required this.item,
    required this.value,
    required this.onChanged,
    required this.currency,
    required this.included,
    required this.onIncludeChanged,
  }) : super(key: key);

  final LineItemModel item;
  final String value;
  final ValueChanged<String?>? onChanged;
  final NumberFormat currency;
  final bool included;
  final ValueChanged<bool>? onIncludeChanged;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final suggestions = <String>[
      ...{...item.categorySuggestions.map((s) => s.category)},
      'Miscellaneous',
      'Groceries',
      'Dining',
      'Transport',
      'Household',
    ];

    return Container(
      decoration: BoxDecoration(
        color: cs.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(12),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          CircleAvatar(
            backgroundColor: cs.secondaryContainer,
            foregroundColor: cs.onSecondaryContainer,
            child: const Icon(Icons.receipt_long),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(item.raw, maxLines: 2, overflow: TextOverflow.ellipsis),
                const SizedBox(height: 8),
                DropdownButtonFormField<String>(
                  value: value,
                  isExpanded: true,
                  items: suggestions
                      .map((c) => DropdownMenuItem<String>(value: c, child: Text(c)))
                      .toList(),
                  onChanged: included ? onChanged : null,
                  decoration: const InputDecoration(
                    labelText: 'Category',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 10),
          ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 96),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  currency.format(item.amount),
                  style: const TextStyle(fontWeight: FontWeight.w700),
                  textAlign: TextAlign.right,
                  overflow: TextOverflow.ellipsis,
                ),
                const SizedBox(height: 6),
                Tooltip(
                  message: included ? 'Tap to exclude' : 'Tap to include',
                  child: Switch.adaptive(value: included, onChanged: onIncludeChanged),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

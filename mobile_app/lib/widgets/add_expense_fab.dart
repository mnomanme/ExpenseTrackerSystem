// Floating action button that offers three ways to add expenses:
// - Upload receipt image (backend OCR)
// - Send free text (backend NER)
// - Manual entry
//
// The popup menu avoids a large bottom sheet while keeping options discoverable.
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models/expense.dart';
import '../services/api_client.dart';
import '../services/db.dart';
import '../widgets/chat_screen.dart';
import '../widgets/confirm_dialog.dart';

class AddExpenseFab extends StatelessWidget {
  final VoidCallback onSaved;
  const AddExpenseFab({super.key, required this.onSaved});

  Future<void> _handleReceipt(BuildContext context) async {
    if (!context.mounted) return;
    final source = await showModalBottomSheet<ImageSource>(
      context: context,
      builder: (_) => SafeArea(
        child: Wrap(children: [
          ListTile(
            leading: const Icon(Icons.photo_library),
            title: const Text('Pick from gallery'),
            onTap: () => Navigator.pop(context, ImageSource.gallery),
          ),
          ListTile(
            leading: const Icon(Icons.photo_camera),
            title: const Text('Take a photo'),
            onTap: () => Navigator.pop(context, ImageSource.camera),
          ),
        ]),
      ),
    );
    if (source == null) return;

    final picker = ImagePicker();
    final x = await picker.pickImage(source: source, imageQuality: 85, maxWidth: 2000);
    if (x == null) return;

    final bytes = await x.readAsBytes();
    final api = ApiClient();
    bool loaderShown = false;
    try {
      // Show a blocking loader while backend processes the receipt
      showDialog(
        context: context,
        barrierDismissible: false,
        builder: (_) => const _BlockingLoader(message: 'Processing receipt…'),
      );
      loaderShown = true;

      final resp = await api.sendReceiptBytes(bytes, fileName: x.name);

      if (loaderShown && context.mounted) {
        Navigator.of(context, rootNavigator: true).pop();
        loaderShown = false;
      }
      if (!context.mounted) return;
      final saved = await showDialog<bool>(
        context: context,
        builder: (_) => ConfirmDialog(items: resp.lineItems),
      );
      if (saved == true) onSaved();
    } catch (e) {
      if (loaderShown && context.mounted) {
        Navigator.of(context, rootNavigator: true).pop();
        loaderShown = false;
      }
      if (context.mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Upload failed: $e')));
      }
    }
  }

  Future<void> _handleText(BuildContext context) async {
  if (!context.mounted) return;
  await Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ChatScreen()));
    onSaved();
  }

  Future<void> _handleManual(BuildContext context) async {
    final amountCtrl = TextEditingController();
    String category = 'Miscellaneous';
    final saved = await showDialog<bool>(
      context: context,
      builder: (context) {
        return AlertDialog(
          title: const Text('Add Expense'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              TextField(
                controller: amountCtrl,
                decoration: const InputDecoration(labelText: 'Amount'),
                keyboardType: const TextInputType.numberWithOptions(decimal: true),
              ),
              const SizedBox(height: 12),
              StatefulBuilder(builder: (context, setS) {
                // Small inline stateful dropdown to avoid a separate widget
                return DropdownButton<String>(
                  value: category,
                  items: const [
                    DropdownMenuItem(value: 'Groceries', child: Text('Groceries')),
                    DropdownMenuItem(value: 'Household', child: Text('Household')),
                    DropdownMenuItem(value: 'Dining', child: Text('Dining')),
                    DropdownMenuItem(value: 'Transport', child: Text('Transport')),
                    DropdownMenuItem(value: 'Miscellaneous', child: Text('Miscellaneous')),
                  ],
                  onChanged: (v) => setS(() => category = v ?? 'Miscellaneous'),
                );
              })
            ],
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('Cancel')),
            ElevatedButton(onPressed: () => Navigator.pop(context, true), child: const Text('Save')),
          ],
        );
      },
    );

    if (saved == true) {
      final amt = double.tryParse(amountCtrl.text.trim());
      if (amt == null) return;
      await ExpenseDb.instance.insert(ExpenseEntity(
        date: DateTime.now(),
        category: category,
        amount: amt,
        description: 'Manual entry',
      ));
      onSaved();
    }
  }

  @override
  Widget build(BuildContext context) {
    return FloatingActionButton(
      onPressed: () {},
      child: PopupMenuButton<int>(
        tooltip: 'Add expense',
        icon: const Icon(Icons.add),
        onSelected: (value) async {
          switch (value) {
            case 1:
              await _handleReceipt(context);
              break;
            case 2:
              await _handleText(context);
              break;
            case 3:
              await _handleManual(context);
              break;
          }
        },
        itemBuilder: (context) => const [
          PopupMenuItem(value: 1, child: ListTile(leading: Icon(Icons.receipt_long), title: Text('Upload receipt image'))),
          PopupMenuItem(value: 2, child: ListTile(leading: Icon(Icons.chat_bubble_outline), title: Text('Send text'))),
          PopupMenuItem(value: 3, child: ListTile(leading: Icon(Icons.add_circle_outline), title: Text('Add manually'))),
        ],
      ),
    );
  }
}

class _BlockingLoader extends StatelessWidget {
  const _BlockingLoader({required this.message});
  final String message;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Dialog(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      child: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            SizedBox(
              height: 28,
              width: 28,
              child: CircularProgressIndicator(color: cs.primary, strokeWidth: 3),
            ),
            const SizedBox(width: 16),
            Flexible(
              child: Text(
                message,
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

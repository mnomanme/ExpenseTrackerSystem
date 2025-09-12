// Simple chat-like UI to send free text to the backend and confirm items.
//
// The messages are ephemeral (not persisted) and exist just to provide quick
// feedback before the user confirms/saves the detected items.
import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../models/expense.dart';
import '../services/api_client.dart';
import '../widgets/confirm_dialog.dart';

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _controller = TextEditingController();
  final _messages = <_Msg>[]; // ephemeral; not persisted
  final _api = ApiClient();
  bool _sending = false;
  final NumberFormat _currency = NumberFormat.simpleCurrency();

  Future<void> _send() async {
    final text = _controller.text.trim();
    if (text.isEmpty || _sending) return;
    setState(() {
      _messages.add(_Msg(text: text, fromUser: true));
      _sending = true;
    });
    _controller.clear();

    try {
      final resp = await _api.sendText(text);
      if (!mounted) return;
      setState(() {
        _messages.add(_Msg(text: 'Detected ${resp.lineItems.length} item(s).', fromUser: false, lineItems: resp.lineItems));
      });

      final saved = await showDialog<bool>(
        context: context,
        builder: (_) => ConfirmDialog(items: resp.lineItems),
      );
      if (saved == true && mounted) {
        // Provide positive feedback after committing to the local DB
        ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Saved to local database')));
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Error: $e')));
      }
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(title: const Text('Chat Extractor')),
      body: Column(
        children: [
          Expanded(
            child: ListView.builder(
              padding: const EdgeInsets.all(12),
              itemCount: _messages.length,
              itemBuilder: (context, index) {
                final m = _messages[index];
                final isUser = m.fromUser;
                final bg = isUser ? cs.primaryContainer : cs.surfaceContainerHighest;
                final fg = isUser ? cs.onPrimaryContainer : Theme.of(context).colorScheme.onSurface;

                final bubble = Container(
                  constraints: const BoxConstraints(maxWidth: 560),
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: bg,
                    borderRadius: BorderRadius.only(
                      topLeft: const Radius.circular(16),
                      topRight: const Radius.circular(16),
                      bottomLeft: Radius.circular(isUser ? 16 : 4),
                      bottomRight: Radius.circular(isUser ? 4 : 16),
                    ),
                  ),
                  child: DefaultTextStyle(
                    style: TextStyle(color: fg),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(m.text, style: const TextStyle(fontSize: 15)),
                        if (m.lineItems != null) ...[
                          const SizedBox(height: 8),
                          Container(
                            decoration: BoxDecoration(
                              color: isUser ? cs.primary.withValues(alpha: 0.08) : cs.surface,
                              borderRadius: BorderRadius.circular(12),
                            ),
                            child: ListView.separated(
                              shrinkWrap: true,
                              physics: const NeverScrollableScrollPhysics(),
                              itemCount: m.lineItems!.length,
                              separatorBuilder: (_, __) => const Divider(height: 1, indent: 12, endIndent: 12),
                              itemBuilder: (_, i) {
                                final it = m.lineItems![i];
                                return ListTile(
                                  dense: true,
                                  leading: CircleAvatar(
                                    radius: 14,
                                    backgroundColor: cs.secondaryContainer,
                                    foregroundColor: cs.onSecondaryContainer,
                                    child: const Icon(Icons.receipt_long, size: 16),
                                  ),
                                  title: Text(it.raw, maxLines: 2, overflow: TextOverflow.ellipsis),
                                  trailing: Text(_currency.format(it.amount), style: const TextStyle(fontWeight: FontWeight.w600)),
                                );
                              },
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                );
                return Align(
                  alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
                  child: Padding(padding: const EdgeInsets.symmetric(vertical: 6), child: bubble),
                );
              },
            ),
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 4, 12, 12),
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _controller,
                      enabled: !_sending,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _send(),
                      decoration: InputDecoration(
                        hintText: 'Type a message…',
                        isDense: true,
                        filled: true,
                        fillColor: cs.surfaceContainerHighest,
                        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(24),
                          borderSide: BorderSide(color: cs.outlineVariant),
                        ),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(24),
                          borderSide: BorderSide(color: cs.outlineVariant),
                        ),
                        focusedBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(24),
                          borderSide: BorderSide(color: cs.primary, width: 1.5),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  _sending
                      ? const SizedBox(height: 40, width: 40, child: Padding(padding: EdgeInsets.all(8), child: CircularProgressIndicator(strokeWidth: 2)))
                      : FilledButton.icon(
                          onPressed: _send,
                          icon: const Icon(Icons.send),
                          label: const Text('Send'),
                        ),
                ],
              ),
            ),
          )
        ],
      ),
    );
  }
}

class _Msg {
  final String text;
  final bool fromUser;
  final List<LineItemModel>? lineItems;
  _Msg({required this.text, required this.fromUser, this.lineItems});
}

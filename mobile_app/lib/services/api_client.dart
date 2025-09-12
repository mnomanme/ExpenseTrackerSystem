// Simple HTTP client for backend API calls used by the app.
// Provides helpers for text and receipt-image extraction.
//
// Base URL resolution order:
// 1) `--dart-define=BASE_URL=...` (compile-time define)
// 2) Android emulator default `http://10.0.2.2:8080/v1`
// 3) Localhost fallback `http://localhost:8080/v1`
import 'dart:convert';
import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import '../models/expense.dart';

const String _envBaseUrl = String.fromEnvironment('BASE_URL');

class ApiClient {
  ApiClient({String? baseUrl}) : baseUrl = baseUrl ?? _resolveBaseUrl();

  final String baseUrl;

  static String _resolveBaseUrl() {
    // Prefer compile-time define, then platform-aware defaults
    if (_envBaseUrl.isNotEmpty) return _envBaseUrl;
    if (kIsWeb) return 'http://localhost:8080/v1';
    try {
      if (Platform.isAndroid) return 'http://10.0.2.2:8080/v1';
    } catch (_) {}
    return 'http://localhost:8080/v1';
  }

  /// Send free text to backend and parse as expenses.
  ///
  /// Throws [Exception] if the HTTP status is not 2xx.
  Future<BackendTextResponse> sendText(String text) async {
    final uri = Uri.parse('$baseUrl/extract/text');
    final resp = await http.post(
      uri,
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'text': text, 'aggregate': 'per_category'}),
    );
    if (resp.statusCode >= 200 && resp.statusCode < 300) {
      final data = jsonDecode(resp.body) as Map<String, dynamic>;
      return BackendTextResponse.fromJson(data);
    }
    throw Exception('Text API failed: ${resp.statusCode} ${resp.body}');
  }

  /// Upload an image as multipart/form-data to extract line items.
  ///
  /// `bytes` are the raw file contents; filename is cosmetic but helps debugging.
  /// Throws [Exception] if the HTTP status is not 2xx.
  Future<BackendReceiptResponse> sendReceiptBytes(List<int> bytes, {String fileName = 'receipt.jpg'}) async {
    final uri = Uri.parse('$baseUrl/extract/receipt');
    final req = http.MultipartRequest('POST', uri)
      ..files.add(http.MultipartFile.fromBytes('image', bytes, filename: fileName))
      ..fields['aggregate'] = 'per_category'
      ..fields['currency'] = 'USD';
    final streamed = await req.send();
    final resp = await http.Response.fromStream(streamed);
    if (resp.statusCode >= 200 && resp.statusCode < 300) {
      final data = jsonDecode(resp.body) as Map<String, dynamic>;
      return BackendReceiptResponse.fromJson(data);
    }
    throw Exception('Receipt API failed: ${resp.statusCode} ${resp.body}');
  }
}

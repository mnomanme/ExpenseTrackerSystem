// Core models representing line items, suggestions, and stored expenses.
//
// These are thin POJOs with from/to JSON helpers so that the same models can be
// used to render API responses and to store local data in SQLite.
/// Category prediction with a probability-like confidence in [0,1].
class CategorySuggestionModel {
  final String category;
  final double confidence;
  CategorySuggestionModel({required this.category, required this.confidence});

  factory CategorySuggestionModel.fromJson(Map<String, dynamic> j) =>
      CategorySuggestionModel(
        category: j['category'] as String,
        confidence: (j['confidence'] as num).toDouble(),
      );

  Map<String, dynamic> toJson() => {
        'category': category,
        'confidence': confidence,
      };
}

/// One detected expense line item (description + amount + optional metadata).
class LineItemModel {
  final String raw;
  final double amount;
  final List<CategorySuggestionModel> categorySuggestions;
  final double? quantity;
  final double? unitPrice;

  LineItemModel({
    required this.raw,
    required this.amount,
    this.categorySuggestions = const [],
    this.quantity,
    this.unitPrice,
  });

  factory LineItemModel.fromJson(Map<String, dynamic> j) => LineItemModel(
        raw: j['raw'] as String,
        amount: (j['amount'] as num).toDouble(),
        categorySuggestions: (j['category_suggestions'] as List? ?? [])
            .map((e) => CategorySuggestionModel.fromJson(e))
            .toList(),
        quantity: (j['quantity'] as num?)?.toDouble(),
        unitPrice: (j['unit_price'] as num?)?.toDouble(),
      );

  Map<String, dynamic> toJson() => {
        'raw': raw,
        'amount': amount,
        'category_suggestions':
            categorySuggestions.map((e) => e.toJson()).toList(),
        'quantity': quantity,
        'unit_price': unitPrice,
      };
}

/// Persisted expense used by the app (local SQLite).
class ExpenseEntity {
  final int? id;
  final DateTime date; // when saved
  final String category;
  final double amount;
  final String description;

  ExpenseEntity({this.id, required this.date, required this.category, required this.amount, required this.description});

  ExpenseEntity copyWith({int? id, DateTime? date, String? category, double? amount, String? description}) =>
      ExpenseEntity(
        id: id ?? this.id,
        date: date ?? this.date,
        category: category ?? this.category,
        amount: amount ?? this.amount,
        description: description ?? this.description,
      );

  Map<String, dynamic> toMap() => {
        'id': id,
        'date': date.toIso8601String(),
        'category': category,
        'amount': amount,
        'description': description,
      };

  factory ExpenseEntity.fromMap(Map<String, dynamic> m) => ExpenseEntity(
        id: m['id'] as int?,
        date: DateTime.parse(m['date'] as String),
        category: m['category'] as String,
        amount: (m['amount'] as num).toDouble(),
        description: m['description'] as String,
      );
}

/// Minimal shape of backend response for `/extract/text`.
class BackendTextResponse {
  final List<LineItemModel> lineItems;
  BackendTextResponse({required this.lineItems});

  factory BackendTextResponse.fromJson(Map<String, dynamic> j) => BackendTextResponse(
        lineItems: (j['line_items'] as List)
            .map((e) => LineItemModel.fromJson(e))
            .toList(),
      );
}

/// Reuses the same shape for receipt extraction (we only use lineItems in-app).
class BackendReceiptResponse extends BackendTextResponse {
  BackendReceiptResponse({required super.lineItems});

  factory BackendReceiptResponse.fromJson(Map<String, dynamic> j) =>
      BackendReceiptResponse(lineItems: (j['line_items'] as List).map((e) => LineItemModel.fromJson(e)).toList());
}

// Minimal SQLite wrapper for local persistence of confirmed expenses.
//
// Schema:
//   expenses(id INTEGER PK AUTOINCREMENT, date TEXT ISO8601, category TEXT,
//            amount REAL, description TEXT)
//
// Note: This DB is per-device only; no sync or migrations are implemented.
import 'dart:async';

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart';

import '../models/expense.dart';

class ExpenseDb {
  static final ExpenseDb instance = ExpenseDb._();
  ExpenseDb._();

  Database? _db;

  Future<Database> get database async {
    if (_db != null) return _db!;
    final dir = await getApplicationDocumentsDirectory();
    final dbPath = p.join(dir.path, 'expenses.db');
    _db = await openDatabase(dbPath, version: 1, onCreate: (db, v) async {
      await db.execute('''
      CREATE TABLE expenses(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        category TEXT NOT NULL,
        amount REAL NOT NULL,
        description TEXT NOT NULL
      )
      ''');
    });
    return _db!;
  }

  Future<int> insert(ExpenseEntity e) async {
    final db = await database;
    return db.insert('expenses', e.toMap());
  }

  Future<List<ExpenseEntity>> all() async {
    final db = await database;
    final rows = await db.query('expenses', orderBy: 'date DESC, id DESC');
    return rows.map(ExpenseEntity.fromMap).toList();
  }

  Future<int> delete(int id) async {
    final db = await database;
    return db.delete('expenses', where: 'id = ?', whereArgs: [id]);
  }
}

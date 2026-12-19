-- Fixture: schema, rows and a join.
CREATE TABLE author (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE book (id INTEGER PRIMARY KEY, author_id INTEGER, title TEXT);

INSERT INTO author (id, name) VALUES (1, 'ada');
INSERT INTO book (id, author_id, title) VALUES (1, 1, 'notes');

SELECT a.name, b.title
FROM author a
JOIN book b ON b.author_id = a.id;

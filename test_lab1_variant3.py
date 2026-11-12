# Модульные тесты к лабораторной работе 1 по ЛОИС (вариант 3).
# Выполнена студентками группы 421702 БГУИР:
#   Адамович Ксения Витальевна, Басак Юлия Павловна, Вегера Мария Павловна
#
# Назначение файла: тесты программы lab1_variant3.py:
#   - математика (граничное произведение, импликация Лукасевича, их свойства);
#   - шаг вывода и полный прямой вывод (в т.ч. сверка с независимой
#     реализацией-эталоном и проверка неподвижной точки);
#   - проверка и разбор ввода (символы, скобки, структура, числа, логика БЗ);
#   - чтение и разбор файлов баз знаний, все файлы папки knowledge_base;
#   - консольный диалог (повтор ввода после ошибки, меню, прерывание ввода);
#   - производительность: время вычислений, масштабирование, память.
#
# Запуск:
#   python test_lab1_variant3.py - все тесты (в конце - таблица замеров)
#   python test_lab1_variant3.py -v - подробный список тестов
#   python test_lab1_variant3.py TestPerformance - только скорость
#   LOIS_PERF_FACTOR=3 python test_lab1_variant3.py - на медленной машине лимиты времени умножаются на 3

#
# Источники:
#   [1] Голенков В.В., Ивашенко В.П., Колб Д.Г., Уваров К.А. Логические
#       основы интеллектуальных систем. Практикум. - Минск: БГУИР, 2011.
#       (правило вывода, формат базы знаний, контрольные вопросы)
#   [2] Блюмин С.Л. и др. Нечеткая логика: алгебраические основы и
#       приложения. - Липецк: ЛЭГИ, 2002. (свойства t-норм и импликаций)
#   [4] Klir G.J., Yuan B. Fuzzy Sets and Fuzzy Logic: Theory and
#       Applications. - Prentice Hall, 1995. (t-норма и импликация
#       Лукасевича; сопряжённость t-нормы и импликации)
#   [11] Python 3 Documentation, unittest - каркас модульных тестов:
#       https://docs.python.org/3/library/unittest.html
#   [12] Python 3 Documentation, unittest.mock - подмена input():
#       https://docs.python.org/3/library/unittest.mock.html
#   [13] Python 3 Documentation, time.perf_counter - замер времени:
#       https://docs.python.org/3/library/time.html#time.perf_counter
#   [14] Python 3 Documentation, tracemalloc - замер памяти:
#       https://docs.python.org/3/library/tracemalloc.html
#   [15] Python 3 Documentation, tempfile, random, itertools, contextlib.

import contextlib
import io
import itertools
import os
import random
import tempfile
import time
import tracemalloc
import unittest
from fractions import Fraction as F
from unittest import mock

import lab1_variant3 as L

# Множитель лимитов времени для медленных компьютеров [13].
PERF = float(os.environ.get("LOIS_PERF_FACTOR", "1"))

# Сетка значений 0, 0.1, ..., 1 для перебора свойств операций.
GRID = [F(i, 10) for i in range(11)]


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def S(d):
    """{'x1': '0.7'} -> {'x1': Fraction(7, 10)}: нечёткое множество."""
    return {k: F(v) for k, v in d.items()}


def run_text(text):
    """Разобрать базу знаний из текста и выполнить вывод."""
    facts, rules = L.parse_kb(text)
    steps, truncated = L.run_inference(facts, rules)
    return facts, rules, steps, truncated


def kb_path(prefix):
    """Путь к файлу базы знаний по префиксу имени (например '01')."""
    for path in L.list_kb_files():
        if os.path.basename(path).startswith(prefix):
            return path
    raise AssertionError(f"нет файла базы знаний {prefix}*")


def is_closed(facts, rules):
    """Неподвижная точка: результат любого правила для любого факта с тем
    же носителем уже лежит в базе знаний."""
    contents = list(facts.values())
    for a_name, b_name in rules:
        a, b = facts[a_name], facts[b_name]
        for f in list(facts.values()):
            if f.keys() == a.keys() and L.infer(f, a, b) not in contents:
                return False
    return True


def oracle_infer(a1, a, b):
    """Независимая «наивная» реализация эталона B'(y) = sup_x T(A'(x), I(A(x), B(y)))
    (импликация записана через две ветви, а не через min)."""
    out = {}
    for y in b:
        best = F(0)
        for x in a:
            imp = F(1) if a[x] <= b[y] else 1 - a[x] + b[y]
            t = a1[x] + imp - 1
            best = max(best, t if t > 0 else F(0))
        out[y] = best
    return out


def run_dialog(inputs):
    """Запуск main() с подменой input(); возвращает (код, весь вывод)."""
    it = iter(inputs)

    def fake_input(prompt=""):
        try:
            value = next(it)
        except StopIteration:
            raise EOFError
        print(prompt + value)         # эхо ввода, как в консоли
        return value

    buf = io.StringIO()
    with mock.patch("builtins.input", fake_input), \
            contextlib.redirect_stdout(buf):
        code = L.main()
    return code, buf.getvalue()


def capture(func, *args, **kwargs):
    """Выполнить func и вернуть (результат, напечатанный текст)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = func(*args, **kwargs)
    return result, buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Математика: t-норма и импликация
# ---------------------------------------------------------------------------
class TestTNorm(unittest.TestCase):
    """T(a, b) = max(0, a + b - 1) [2], [4]."""

    def test_known_values(self):
        cases = [("0.9", "0.8", "0.7"), ("0.5", "0.5", "0"),
                 ("0.3", "0.7", "0"), ("1", "1", "1"), ("0", "0", "0"),
                 ("0.6", "0.9", "0.5"), ("1", "0.4", "0.4")]
        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertEqual(L.t_norm(F(a), F(b)), F(expected))

    def test_boundary_conditions(self):
        """T(a, 1) = a, T(a, 0) = 0."""
        for a in GRID:
            self.assertEqual(L.t_norm(a, F(1)), a)
            self.assertEqual(L.t_norm(a, F(0)), F(0))

    def test_commutative(self):
        for a, b in itertools.product(GRID, GRID):
            self.assertEqual(L.t_norm(a, b), L.t_norm(b, a))

    def test_associative(self):
        for a, b, c in itertools.product(GRID, GRID, GRID):
            self.assertEqual(L.t_norm(L.t_norm(a, b), c),
                             L.t_norm(a, L.t_norm(b, c)))

    def test_monotone(self):
        """a <= a2  =>  T(a, b) <= T(a2, b)."""
        for a, a2, b in itertools.product(GRID, GRID, GRID):
            if a <= a2:
                self.assertLessEqual(L.t_norm(a, b), L.t_norm(a2, b))

    def test_range(self):
        for a, b in itertools.product(GRID, GRID):
            self.assertTrue(F(0) <= L.t_norm(a, b) <= F(1))


class TestImplication(unittest.TestCase):
    """I(a, b) = min(1, 1 - a + b) [2], [4]."""

    def test_known_values(self):
        cases = [("0.7", "0.4", "0.7"), ("0.4", "0.7", "1"),
                 ("0.5", "0.5", "1"), ("1", "0.3", "0.3"),
                 ("0", "0.3", "1"), ("0.9", "0", "0.1"), ("1", "0", "0")]
        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertEqual(L.implication(F(a), F(b)), F(expected))

    def test_equals_one_iff_a_le_b(self):
        for a, b in itertools.product(GRID, GRID):
            self.assertEqual(L.implication(a, b) == 1, a <= b)

    def test_boundary_conditions(self):
        """I(1, b) = b, I(0, b) = 1, I(a, 0) = 1 - a, I(a, 1) = 1."""
        for x in GRID:
            self.assertEqual(L.implication(F(1), x), x)
            self.assertEqual(L.implication(F(0), x), F(1))
            self.assertEqual(L.implication(x, F(0)), 1 - x)
            self.assertEqual(L.implication(x, F(1)), F(1))

    def test_monotonicity(self):
        """Убывает по первому аргументу и возрастает по второму."""
        for a, a2, b in itertools.product(GRID, GRID, GRID):
            if a <= a2:
                self.assertGreaterEqual(L.implication(a, b),
                                        L.implication(a2, b))
                self.assertLessEqual(L.implication(b, a),
                                     L.implication(b, a2))

    def test_range(self):
        for a, b in itertools.product(GRID, GRID):
            self.assertTrue(F(0) <= L.implication(a, b) <= F(1))

    def test_residuation(self):
        """Сопряжённость: T(a, c) <= b  <=>  c <= I(a, b) [4]."""
        for a, b, c in itertools.product(GRID, GRID, GRID):
            self.assertEqual(L.t_norm(a, c) <= b, c <= L.implication(a, b),
                             msg=f"a={a}, b={b}, c={c}")

    def test_exact_arithmetic_no_float_error(self):
        """С float 0.7 + 0.3 - 1 даёт погрешность; с Fraction - точный 0."""
        self.assertEqual(L.t_norm(F("0.3"), F("0.7")), 0)
        self.assertEqual(L.implication(F("0.7"), F("0.4")), F("0.7"))
        self.assertEqual(L.implication(F("0.3"), F("0.3")), 1)


# ---------------------------------------------------------------------------
# 2. Шаг вывода infer
# ---------------------------------------------------------------------------
class TestInfer(unittest.TestCase):
    A = S({"x1": "0.7", "x2": "1"})
    B = S({"y1": "1", "y3": "0.5", "y2": "0.4"})

    def test_hand_calculated_example(self):
        """C = {x1: 0.9, x2: 0.5} -> {y1: 0.9, y3: 0.7, y2: 0.6} (вручную)."""
        c = S({"x1": "0.9", "x2": "0.5"})
        self.assertEqual(L.infer(c, self.A, self.B),
                         S({"y1": "0.9", "y3": "0.7", "y2": "0.6"}))

    def test_a_prime_equals_a_gives_b(self):
        self.assertEqual(L.infer(self.A, self.A, self.B), self.B)

    def test_generalized_modus_ponens_property(self):
        """Для A' = A: B'(y) = min(B(y), высота A) - перебор малых множеств."""
        vals = [F(0), F("0.3"), F("0.5"), F(1)]
        for a1, a2 in itertools.product(vals, vals):
            a = {"x1": a1, "x2": a2}
            for b1, b2 in itertools.product(vals, vals):
                b = {"y1": b1, "y2": b2}
                height = max(a1, a2)
                expected = {y: min(v, height) for y, v in b.items()}
                self.assertEqual(L.infer(a, a, b), expected)

    def test_crisp_singleton_gives_implication_row(self):
        """A' = {x0: 1, остальные 0}  =>  B'(y) = I(A(x0), B(y))."""
        a = S({"x1": "0.9", "x2": "0.2"})
        b = S({"y1": "0.3", "y2": "0.1"})
        a1 = S({"x1": "1", "x2": "0"})
        expected = {y: L.implication(a["x1"], v) for y, v in b.items()}
        self.assertEqual(L.infer(a1, a, b), expected)

    def test_zero_a_prime_gives_zero(self):
        zero = {x: F(0) for x in self.A}
        self.assertEqual(L.infer(zero, self.A, self.B),
                         {y: F(0) for y in self.B})

    def test_monotone_in_a_prime(self):
        small = S({"x1": "0.2", "x2": "0.5"})
        big = S({"x1": "0.4", "x2": "0.9"})
        r1, r2 = (L.infer(s, self.A, self.B) for s in (small, big))
        for y in self.B:
            self.assertLessEqual(r1[y], r2[y])

    def test_result_keys_and_range(self):
        c = S({"x1": "0.9", "x2": "0.5"})
        r = L.infer(c, self.A, self.B)
        self.assertEqual(set(r), set(self.B))
        self.assertTrue(all(F(0) <= v <= F(1) for v in r.values()))

    def test_single_element_sets(self):
        a, b = S({"x": "0.7"}), S({"y": "0.4"})
        self.assertEqual(L.infer(S({"x": "0.3"}), a, b), S({"y": "0"}))

    def test_matches_oracle_on_random_sets(self):
        rnd = random.Random(12345)
        for _ in range(300):
            n, m = rnd.randint(1, 6), rnd.randint(1, 6)
            a = {f"x{i}": F(rnd.randint(0, 100), 100) for i in range(n)}
            a1 = {f"x{i}": F(rnd.randint(0, 100), 100) for i in range(n)}
            b = {f"y{j}": F(rnd.randint(0, 100), 100) for j in range(m)}
            self.assertEqual(L.infer(a1, a, b), oracle_infer(a1, a, b))


# ---------------------------------------------------------------------------
# 3. Форматирование вывода
# ---------------------------------------------------------------------------
class TestFormatting(unittest.TestCase):
    def test_fmt(self):
        cases = [(F(1), "1"), (F(0), "0"), (F(1, 2), "0.5"),
                 (F("0.25"), "0.25"), (F("0.70"), "0.7"),
                 (F("0.001"), "0.001"), (F(1, 3), "0." + "3" * 100)]
        for q, expected in cases:
            with self.subTest(q=q):
                self.assertEqual(L.fmt(q), expected)

    def test_set_to_str_keeps_order(self):
        s = {"y1": F(1), "y3": F("0.5"), "y2": F("0.4")}
        self.assertEqual(L.set_to_str(s), "{<y1, 1>, <y3, 0.5>, <y2, 0.4>}")

    def test_kind(self):
        self.assertEqual(L.kind(S({"x": "1", "y": "0.2"})), "нормальное")
        self.assertEqual(L.kind(S({"x": "0.99"})), "субнормальное")
        self.assertEqual(L.kind(S({"x": "0"})), "субнормальное")

    def test_print_implication_matrix(self):
        a = S({"x1": "0.7", "x2": "1"})
        b = S({"y1": "1", "y3": "0.5", "y2": "0.4"})
        _, out = capture(L.print_implication_matrix, "A", "B", a, b)
        self.assertIn("A ~> B", out)
        rows = [r.split() for r in out.strip().splitlines()]
        self.assertEqual(rows[2][1:], ["1", "0.8", "0.7"])   # x1
        self.assertEqual(rows[3][1:], ["1", "0.5", "0.4"])   # x2

    def test_print_problem_with_caret(self):
        err = L.InputError("тест", 4)
        _, out = capture(L.print_problem, "A = {", err, 3)
        self.assertIn("Строка 3: тест.", out)
        lines = out.splitlines()
        self.assertEqual(lines[1], "    A = {")
        self.assertEqual(lines[2], "    " + " " * 4 + "^")

    def test_print_problem_without_position(self):
        _, out = capture(L.print_problem, "A -> B", L.InputError("тест"))
        self.assertEqual(out.strip(), "тест.")


# ---------------------------------------------------------------------------
# 4. Проверка символов и скобок
# ---------------------------------------------------------------------------
class TestCheckCharacters(unittest.TestCase):
    def test_valid_lines_pass(self):
        for line in ["A = {<x1, 0.7>}", "A(x) ~> B(y)", "A_1={<1,+0.5>,<b,-1>}"]:
            L.check_characters(line)

    def test_invalid_symbols(self):
        cases = [("А = {}", 0, "латинские"),         # кириллица
                 ("A = [<x,1>]", 4, "квадратные"),
                 ("A = {<x;1>}", 7, "запятая"),
                 ("A → B", 2, "~>"),
                 ("A = {<x1, 0.5>} #", 16, "недопустимый"),
                 ("A = '{}'", 4, "кавычки"),
                 ("A = {<x–1, 1>}", 7, "дефис"),
                 ("A = {<x, 1>}$", 12, "допустимы")]
        for line, pos, hint in cases:
            with self.subTest(line=line):
                with self.assertRaises(L.InputError) as cm:
                    L.check_characters(line)
                self.assertEqual(cm.exception.pos, pos)
                self.assertIn(hint, str(cm.exception))


class TestCheckBrackets(unittest.TestCase):
    def err(self, text, is_fact=True):
        with self.assertRaises(L.InputError) as cm:
            L.check_brackets(text, is_fact)
        return cm.exception

    def test_valid(self):
        L.check_brackets("A = {<x1, 0.7>, <x2, 1>}", True)
        L.check_brackets("A(x) = {<x1, 1>}", True)
        L.check_brackets("A(x)   B(y)", False)

    def test_unclosed_brace(self):
        e = self.err("A = {<x1, 0.7>")
        self.assertIn("не закрыта", str(e))
        self.assertEqual(e.pos, 4)

    def test_unclosed_angle(self):
        e = self.err("A = {<x1, 0.7}")
        self.assertIn("закрыта скобкой '}'", str(e))

    def test_mismatched_pair(self):
        line = "A = {<x1, 0.7}>"
        e = self.err(line)
        self.assertIn("ожидалась '>'", str(e))
        self.assertEqual(e.pos, line.index("}"))

    def test_extra_closing(self):
        e = self.err("A = {<x1, 1>}}")
        self.assertIn("лишняя закрывающая", str(e))
        self.assertEqual(e.pos, 13)
        self.assertIn("лишняя закрывающая", str(self.err("A) = {<x,1>}")))

    def test_nested_angles(self):
        e = self.err("A = {<x1, 0.7>, <<x2, 1>>}")
        self.assertIn("угловые скобки", str(e))
        self.assertEqual(e.pos, 17)

    def test_angle_outside_braces(self):
        e = self.err("A = <x1, 0.7>}")
        self.assertIn("угловые скобки", str(e))
        self.assertEqual(e.pos, 4)

    def test_two_brace_groups(self):
        e = self.err("A = {<x,1>}{<y,1>}")
        self.assertIn("одна пара", str(e))
        self.assertEqual(e.pos, 11)

    def test_brace_inside_parentheses(self):
        self.assertIn("внутри других скобок", str(self.err("A(x = {<x,1>}")))

    def test_parentheses_inside_braces(self):
        e = self.err("A = {(x), <x,1>}")
        self.assertIn("круглые скобки", str(e))

    def test_parentheses_content(self):
        for line in ["A() = {<x,1>}", "A(1) = {<x,1>}", "A(x y) = {<x,1>}",
                     "A(1+2) = {<x,1>}"]:
            with self.subTest(line=line):
                e = self.err(line)
                self.assertIn("в круглых скобках", str(e))
                self.assertEqual(e.pos, 1)

    def test_braces_not_allowed_in_rule(self):
        self.assertIn("только в факте", str(self.err("{A}   B", False)))
        self.assertIn("только в факте", str(self.err("<A   B", False)))

    def test_nested_parentheses_in_rule(self):
        self.assertIn("круглые скобки", str(self.err("A((x))   B", False)))


# ---------------------------------------------------------------------------
# 5. Числа, пары, множества
# ---------------------------------------------------------------------------
class TestParseDegree(unittest.TestCase):
    def test_valid(self):
        cases = [("0", 0), ("1", 1), ("0.5", F(1, 2)), ("1.0", 1),
                 ("0.000", 0), ("+0.5", F(1, 2)), ("0.123456", F(123456, 10**6))]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(L.parse_degree(text, 0), F(expected))

    def test_not_a_number(self):
        for text in [".5", "1.", "abc", "1e-1", "0,5", "1/2", "--1", "0.5.1"]:
            with self.subTest(text=text):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_degree(text, 7)
                self.assertIn("не является числом", str(cm.exception))
                self.assertEqual(cm.exception.pos, 7)

    def test_out_of_range(self):
        for text in ["1.2", "-0.1", "2", "1.0001", "-1"]:
            with self.subTest(text=text):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_degree(text, 0)
                self.assertIn("вне отрезка [0, 1]", str(cm.exception))

    def test_empty(self):
        with self.assertRaises(L.InputError):
            L.parse_degree("", 0)


class TestParsePair(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(L.parse_pair("x1, 0.7", 0), ("x1", F("0.7")))
        self.assertEqual(L.parse_pair("  1 ,1 ", 0), ("1", F(1)))

    def test_errors(self):
        cases = [("x1", "нет запятой"), ("x1, 0,7", "лишняя запятая"),
                 (", 0.5", "не указан элемент"),
                 ("x-1, 0.5", "недопустимое имя элемента"),
                 ("x1, ", "не указана степень"),
                 ("x1, 1.5", "вне отрезка")]
        for content, hint in cases:
            with self.subTest(content=content):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_pair(content, 3)
                self.assertIn(hint, str(cm.exception))


class TestParseSet(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(L.parse_set("<x1, 0.7>, <x2, 1>", 0),
                         S({"x1": "0.7", "x2": "1"}))
        self.assertEqual(L.parse_set(" <x,1> ", 0), S({"x": "1"}))

    def test_keeps_order(self):
        s = L.parse_set("<z,1>,<a,0>,<m,0.5>", 0)
        self.assertEqual(list(s), ["z", "a", "m"])

    def test_errors(self):
        cases = [("", "не может быть пустым"),
                 ("abc", "нет ни одной пары"),
                 (",<x,1>", "лишняя запятая в начале"),
                 ("abc <x,1>", "лишний текст"),
                 ("<x,1> <y,1>", "нет запятой"),
                 ("<x,1>,,<y,1>", "найдено ',,'"),
                 ("<x,1>,", "лишняя запятая в конце"),
                 ("<x,1> abc", "после последней пары"),
                 ("<x,1>, <x,0.5>", "повторяется"),
                 ("<x,2>", "вне отрезка")]
        for body, hint in cases:
            with self.subTest(body=body):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_set(body, 0)
                self.assertIn(hint, str(cm.exception))

    def test_error_position_uses_base(self):
        with self.assertRaises(L.InputError) as cm:
            L.parse_set("<x,1>, <y,5>", 10)
        self.assertEqual(cm.exception.pos, 10 + 7)


# ---------------------------------------------------------------------------
# 6. Факты и правила
# ---------------------------------------------------------------------------
class TestParseFact(unittest.TestCase):
    def test_valid_forms(self):
        cases = ["A = {<x1, 0.7>}", "A(x)={<x1,0.7>,<x2,1>}",
                 "  Ab_1 =  { <1, 1> }  ", "A = {<x1,0.7>, <x2,1>, <x3,0>}"]
        for line in cases:
            with self.subTest(line=line):
                name, s = L.parse_fact(line.strip(), {})
                self.assertTrue(name.startswith("A"))
                self.assertTrue(s)

    def test_result(self):
        name, s = L.parse_fact("B(y) = {<y1, 1>, <y2, 0.4>}", {})
        self.assertEqual(name, "B")
        self.assertEqual(s, S({"y1": "1", "y2": "0.4"}))

    def test_errors(self):
        cases = [
            ("A {<x,1>}", "нет знака '='", None),
            ("A == {<x,1>}", "ровно один знак '='", 3),
            ("A = {<x,1>} = 5", "ровно один знак '='", 12),
            ("A = {<x,1>} = {<y,1>}", "одна пара фигурных", 14),
            ("A = <x,1>", "угловые скобки", 4),
            ("A = B", "справа от '='", 4),
            ("A = {<x,1>", "не закрыта", 4),
            ("A = {<x,1>}}", "лишняя закрывающая", 11),
            ("A = {<x,1}>", "закрыта скобкой", 9),
            ("= {<x,1>}", "не указано имя", 0),
            ("1A = {<x,1>}", "ожидалось имя", 0),
            ("A B = {<x,1>}", "ожидалось имя", 0),
            ("A() = {<x,1>}", "в круглых скобках", 1),
            ("А = {<x,1>}", "недопустимый символ", 0),
            ("A = {<x,1.5>}", "вне отрезка", None),
            ("A = {<x,0,5>}", "лишняя запятая", None),
            ("A = {<x,1>, <x,0>}", "повторяется", None),
            ("A = {}", "не может быть пустым", None),
            ("A ~> B", "только в правиле", 2),
        ]
        for line, hint, pos in cases:
            with self.subTest(line=line):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_fact(line, {})
                self.assertIn(hint, str(cm.exception))
                if pos is not None:
                    self.assertEqual(cm.exception.pos, pos)

    def test_duplicate_name(self):
        with self.assertRaises(L.InputError) as cm:
            L.parse_fact("A = {<x,1>}", {"A": S({"x": "1"})})
        self.assertIn("уже определено", str(cm.exception))

    def test_names_are_case_sensitive(self):
        name, _ = L.parse_fact("a = {<x,1>}", {"A": S({"x": "1"})})
        self.assertEqual(name, "a")


class TestParseRule(unittest.TestCase):
    FACTS = {"A": S({"x": "1"}), "B": S({"y": "1"}), "C": S({"z": "1"})}

    def test_valid_forms(self):
        for line in ["A ~> B", "A(x)~>B(y)", "  A   ~>   B  ", "A(x) ~> B"]:
            with self.subTest(line=line):
                self.assertEqual(L.parse_rule(line.strip(), self.FACTS, []),
                                 ("A", "B"))

    def test_self_rule_is_valid(self):
        self.assertEqual(L.parse_rule("A ~> A", self.FACTS, []), ("A", "A"))

    def test_errors(self):
        cases = [
            ("A B", "нет знака импликации"),
            ("A -> B", "найдено '->'"),
            ("A => B", "найдено '=>'"),
            ("A ~> B ~> C", "ровно одна импликация"),
            ("A ~ B", "нет знака импликации"),
            ("A ~> ", "справа от '~>' не указано"),
            ("~> B", "слева от '~>' не указано"),
            ("A(x ~> B", "не закрыта"),
            ("A(x)) ~> B", "лишняя закрывающая"),
            ("A() ~> B", "в круглых скобках"),
            ("A ~> B)", "лишняя закрывающая"),
            ("{A} ~> B", "недопустим в правиле"),
            ("A = B ~> C", "недопустим в правиле"),
            ("A, B ~> C", "недопустим в правиле"),
            ("А ~> B", "недопустимый символ"),
            ("1A ~> B", "ожидалось имя"),
            ("A ~> 2B", "ожидалось имя"),
        ]
        for line, hint in cases:
            with self.subTest(line=line):
                with self.assertRaises(L.InputError) as cm:
                    L.parse_rule(line, self.FACTS, [])
                self.assertIn(hint, str(cm.exception))

    def test_lone_tilde_position(self):
        with self.assertRaises(L.InputError) as cm:
            L.parse_rule("A ~> B ~ C", self.FACTS, [])
        self.assertEqual(cm.exception.pos, 7)

    def test_unknown_set(self):
        with self.assertRaises(L.UnknownSetError) as cm:
            L.parse_rule("A ~> Z", self.FACTS, [])
        self.assertEqual(cm.exception.name, "Z")
        self.assertIn("не определено", str(cm.exception))
        with self.assertRaises(L.UnknownSetError) as cm:
            L.parse_rule("Q ~> B", self.FACTS, [])
        self.assertEqual(cm.exception.name, "Q")

    def test_duplicate_rule(self):
        with self.assertRaises(L.InputError) as cm:
            L.parse_rule("A(x) ~> B(y)", self.FACTS, [("A", "B")])
        self.assertIn("уже введено", str(cm.exception))


# ---------------------------------------------------------------------------
# 7. Прямой вывод
# ---------------------------------------------------------------------------
class TestRunInference(unittest.TestCase):
    def test_basic_example(self):
        facts, rules, steps, truncated = run_text(
            "A = {<x1, 0.7>, <x2, 1>}\n"
            "B = {<y1, 1>, <y3, 0.5>, <y2, 0.4>}\n"
            "C = {<x1, 0.9>, <x2, 0.5>}\n"
            "A(x) ~> B(y)\n")
        self.assertFalse(truncated)
        self.assertEqual(len(facts), 4)
        self.assertEqual(facts["I4"], S({"y1": "0.9", "y3": "0.7",
                                         "y2": "0.6"}))
        self.assertEqual(len(steps), 2)
        self.assertIn("совпадает с B", steps[0])
        self.assertTrue(steps[1].startswith("I4 = C /~\\ (A~>B) = "))
        self.assertTrue(steps[1].endswith("[субнормальное]"))

    def test_chain_of_two_rules(self):
        facts, rules, steps, truncated = run_text(
            "A = {<x1, 0.7>, <x2, 0.8>, <x3, 0.2>}\n"
            "B = {<y1, 1>, <y3, 0.5>, <y2, 0.4>}\n"
            "C = {<x1, 0.4>, <x2, 0.1>, <x3, 1>}\n"
            "A ~> B\nB ~> C\n")
        self.assertFalse(truncated)
        # A' = A: min(B, высота A = 0.8)
        self.assertIn(S({"y1": "0.8", "y3": "0.5", "y2": "0.4"}),
                      facts.values())
        # результат первого правила попал под второе: есть новые множества над x
        self.assertTrue(any(f.keys() == {"x1", "x2", "x3"}
                            for n, f in facts.items() if n.startswith("I")))
        self.assertTrue(is_closed(facts, rules))

    def test_decay_chain_terminates(self):
        facts, rules, steps, truncated = run_text(
            "A = {<x1,0.4>,<x2,0.1>,<x3,0.4>}\n"
            "B = {<x1,0>,<x2,0>,<x3,0>}\n"
            "C = {<x1,1>,<x2,1>,<x3,1>}\n"
            "A ~> B\n")
        self.assertFalse(truncated)
        self.assertEqual(len(facts), 3 + 9)
        for k in range(1, 10):
            expected = {x: F(10 - k, 10) for x in ("x1", "x2", "x3")}
            self.assertIn(expected, facts.values())

    def test_fixpoint_second_run_adds_nothing(self):
        facts, rules, _, _ = run_text(
            "A={<x1,0.6>,<x2,0.9>}\nB={<x1,0.5>,<x2,1>}\nC={<x1,0.3>,<x2,0.8>}\n"
            "A~>B\nB~>A\nC~>A\n")
        n = len(facts)
        steps, truncated = L.run_inference(facts, rules)
        self.assertEqual(len(facts), n)
        self.assertFalse(truncated)
        self.assertTrue(all("совпадает с" in s for s in steps))
        self.assertTrue(is_closed(facts, rules))

    def test_no_duplicate_contents(self):
        facts, *_ = run_text(
            "A={<x1,0.6>,<x2,0.9>}\nB={<x1,0.5>,<x2,1>}\nC={<x1,0.3>,<x2,0.8>}\n"
            "A~>B\nB~>A\nC~>A\n")
        contents = [frozenset(f.items()) for n, f in facts.items()
                    if n.startswith("I")]
        self.assertEqual(len(contents), len(set(contents)))

    def test_new_names_do_not_clash_with_user_names(self):
        # пользовательское имя I5 совпадает с первым кандидатом на новое имя
        facts, *_ = run_text(
            "A = {<x1, 0.7>, <x2, 1>}\nI5 = {<y1, 0>}\n"
            "B = {<y1, 1>}\nC = {<x1, 0.9>, <x2, 0.5>}\nA ~> B\n")
        self.assertEqual(facts["I5"], S({"y1": "0"}))      # не затёрт
        new = [n for n in facts if n not in "A B C I5".split()]
        self.assertEqual(new, ["I6"])

    def test_only_same_support_is_used(self):
        facts, rules, steps, _ = run_text(
            "A={<x1,1>}\nB={<y1,0.5>}\nD={<z1,0.3>}\nA~>B\n")
        self.assertEqual(len(facts), 3)          # D не подходит под A
        self.assertFalse(any("D /~" in s for s in steps))

    def test_same_content_given_twice_is_not_added(self):
        facts, *_ = run_text("A={<x,1>}\nB={<y,0.5>}\nC={<x,1>}\nA~>B\n")
        self.assertEqual(len(facts), 3)

    def test_max_facts_truncation(self):
        text = ("A={<x1,0.4>,<x2,0.1>,<x3,0.4>}\nB={<x1,0>,<x2,0>,<x3,0>}\n"
                "C={<x1,1>,<x2,1>,<x3,1>}\nA~>B\n")
        with mock.patch.object(L, "MAX_FACTS", 5):
            facts, _, steps, truncated = run_text(text)
        self.assertTrue(truncated)
        self.assertEqual(len(facts), 5)

    def test_all_values_stay_in_unit_interval(self):
        rnd = random.Random(7)
        for _ in range(30):
            lines = []
            for name, prefix in zip("ABC", "xyx"):
                els = ", ".join(f"<{prefix}{i}, {rnd.randint(0, 20) / 20:g}>"
                                for i in range(3))
                lines.append(f"{name} = {{{els}}}")
            lines += ["A ~> B", "B ~> C"]
            facts, rules, _, truncated = run_text("\n".join(lines))
            self.assertFalse(truncated)
            for s in facts.values():
                self.assertTrue(all(F(0) <= v <= F(1) for v in s.values()))
            self.assertTrue(is_closed(facts, rules))


# ---------------------------------------------------------------------------
# 8. База знаний: разбор текста и файлов
# ---------------------------------------------------------------------------
class TestParseKB(unittest.TestCase):
    def problems(self, text):
        with self.assertRaises(L.KBError) as cm:
            L.parse_kb(text)
        return cm.exception.problems

    def test_valid_with_comments_and_blank_lines(self):
        facts, rules = L.parse_kb(
            "# комментарий\n\n// тоже комментарий\n"
            "A = {<x,1>}\n   \nB(y) = {<y,0.5>}\nA(x) ~> B(y)\n")
        self.assertEqual(list(facts), ["A", "B"])
        self.assertEqual(rules, [("A", "B")])

    def test_rule_before_fact_is_allowed(self):
        facts, rules = L.parse_kb("A ~> B\nA = {<x,1>}\nB = {<y,1>}\n")
        self.assertEqual(rules, [("A", "B")])

    def test_windows_line_endings(self):
        facts, rules = L.parse_kb("A = {<x,1>}\r\nB = {<y,1>}\r\nA ~> B\r\n")
        self.assertEqual(len(facts), 2)

    def test_collects_all_errors_with_line_numbers(self):
        p = self.problems("A = {<x,2>}\nB = {<y,1>}\nB = {<y,0>}\n"
                          "A ~> B\nC -> B\nB ~> Q\n")
        self.assertEqual([n for n, _, _ in p], [1, 3, 5, 6])
        self.assertIn("вне отрезка", str(p[0][2]))
        self.assertIn("уже определено", str(p[1][2]))
        self.assertIn("нет знака импликации", str(p[2][2]))
        self.assertIn("'Q' не определено", str(p[3][2]))

    def test_rule_with_broken_fact_gives_no_cascade_error(self):
        p = self.problems("A = {<x,2>}\nB = {<y,1>}\nA ~> B\n")
        self.assertEqual(len(p), 1)                 # только ошибка в факте

    def test_duplicate_fact_name_is_not_marked_broken(self):
        p = self.problems("A = {<x,1>}\nA = {<x,2>}\nB={<y,1>}\nA ~> B\n")
        self.assertEqual([n for n, _, _ in p], [2])

    def test_duplicate_rule(self):
        p = self.problems("A={<x,1>}\nB={<y,1>}\nA~>B\nA(x)~>B(y)\n")
        self.assertEqual([n for n, _, _ in p], [4])

    def test_no_facts(self):
        p = self.problems("# только комментарий\n")
        self.assertIn("нет ни одного факта", str(p[0][2]))

    def test_no_rules(self):
        p = self.problems("A = {<x,1>}\n")
        self.assertIn("нет ни одного правила", str(p[0][2]))

    def test_only_rules(self):
        p = self.problems("A ~> B\n")
        self.assertEqual(len(p), 1)                 # 'A' не определено...
        self.assertIsInstance(p[0][2], L.UnknownSetError)

    def test_error_carries_position(self):
        p = self.problems("A = {<x,1>, <y,7>}\nB = {<y,1>}\nA ~> B\n")
        lineno, line, err = p[0]
        self.assertEqual(lineno, 1)
        self.assertTrue(line[err.pos:].startswith("<y,7>"))


class TestReadFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def test_load_ok(self):
        p = self.write("kb.txt", "A = {<x,1>}\nB = {<y,1>}\nA ~> B\n")
        facts, rules = L.load_kb(p)
        self.assertEqual(rules, [("A", "B")])

    def test_utf8_with_bom(self):
        p = self.write("kb.txt", b"\xef\xbb\xbfA = {<x,1>}\nB = {<y,1>}\nA ~> B\n")
        self.assertEqual(len(L.load_kb(p)[0]), 2)

    def test_not_found(self):
        with self.assertRaises(L.InputError) as cm:
            L.read_text_file(os.path.join(self.tmp.name, "none.txt"))
        self.assertIn("не найден", str(cm.exception))

    def test_directory(self):
        with self.assertRaises(L.InputError) as cm:
            L.read_text_file(self.tmp.name)
        self.assertIn("папка", str(cm.exception))

    def test_empty_file(self):
        for data in ("", "   \n\n  "):
            p = self.write("e.txt", data)
            with self.assertRaises(L.InputError) as cm:
                L.read_text_file(p)
            self.assertIn("пуст", str(cm.exception))

    def test_bad_encoding(self):
        p = self.write("bad.txt", b"A = {<x,1>}\n\xff\xfe\xfa")
        with self.assertRaises(L.InputError) as cm:
            L.read_text_file(p)
        self.assertIn("UTF-8", str(cm.exception))

    def test_too_big(self):
        p = self.write("big.txt", "A" * 50)
        with mock.patch.object(L, "MAX_KB_BYTES", 10):
            with self.assertRaises(L.InputError) as cm:
                L.read_text_file(p)
        self.assertIn("слишком большой", str(cm.exception))

    def test_permission_error(self):
        p = self.write("kb.txt", "A")
        with mock.patch("builtins.open", side_effect=PermissionError):
            with self.assertRaises(L.InputError) as cm:
                L.read_text_file(p)
        self.assertIn("нет прав", str(cm.exception))

    def test_other_os_error(self):
        p = self.write("kb.txt", "A")
        with mock.patch("builtins.open", side_effect=OSError("сбой диска")):
            with self.assertRaises(L.InputError) as cm:
                L.read_text_file(p)
        self.assertIn("сбой диска", str(cm.exception))

    def test_list_kb_files(self):
        for name in ("b.txt", "a.txt", "c.TXT", "d.md", "e.py"):
            self.write(name, "x")
        names = [os.path.basename(p) for p in L.list_kb_files(self.tmp.name)]
        self.assertEqual(names, ["a.txt", "b.txt", "c.TXT"])

    def test_list_kb_files_missing_dir(self):
        self.assertEqual(L.list_kb_files(os.path.join(self.tmp.name, "no")), [])


class TestKnowledgeBaseFiles(unittest.TestCase):
    """Проверка всех готовых тестовых баз из папки knowledge_base."""

    def test_folder_is_not_empty(self):
        self.assertGreaterEqual(len(L.list_kb_files()), 12)

    def test_every_valid_file_loads_and_terminates(self):
        for path in L.list_kb_files():
            name = os.path.basename(path)
            if name.startswith("99_"):
                continue
            with self.subTest(file=name):
                facts, rules = L.load_kb(path)
                steps, truncated = L.run_inference(facts, rules)
                self.assertFalse(truncated)
                self.assertTrue(is_closed(facts, rules))
                self.assertTrue(all(F(0) <= v <= 1 for s in facts.values()
                                    for v in s.values()))

    def test_error_demo_file(self):
        with self.assertRaises(L.KBError) as cm:
            L.load_kb(kb_path("99_"))
        self.assertEqual([n for n, _, _ in cm.exception.problems],
                         [3, 4, 5, 6, 9, 10])

    def load(self, prefix):
        facts, rules = L.load_kb(kb_path(prefix))
        return facts, rules

    def test_01_basic(self):
        facts, rules = self.load("01_")
        L.run_inference(facts, rules)
        self.assertEqual(facts["I4"], S({"y1": "0.9", "y3": "0.7",
                                         "y2": "0.6"}))
        self.assertEqual(len(facts), 4)

    def test_02_chain(self):
        facts, rules = self.load("02_")
        L.run_inference(facts, rules)
        self.assertIn(S({"y1": "0.8", "y3": "0.5", "y2": "0.4"}),
                      facts.values())

    def test_03_q1_normal_premise_gives_subnormal(self):
        facts, rules = self.load("03_")
        a, b, c = facts["A"], facts["B"], facts["C"]
        self.assertEqual(max(a.values()), 1)
        self.assertEqual(max(b.values()), 1)
        r = L.infer(c, a, b)
        self.assertEqual(r, S({"y1": "0.9", "y2": "0.9", "y3": "0.9"}))
        self.assertLess(max(r.values()), 1)
        self.assertLessEqual(max(r.values()), max(c.values()))

    def test_04_q2_subnormal_premise_gives_normal(self):
        facts, rules = self.load("04_")
        a, b, c = facts["A"], facts["B"], facts["C"]
        self.assertLess(max(a.values()), 1)
        self.assertLess(max(b.values()), 1)
        self.assertEqual(L.infer(c, a, b), S({"y1": "1", "y2": "1",
                                              "y3": "1"}))

    def test_05_to_07_b_prime_equals_b(self):
        for prefix in ("05_", "06_", "07_"):
            with self.subTest(file=prefix):
                facts, _ = self.load(prefix)
                a, b = facts["A"], facts["B"]
                self.assertEqual(L.infer(a, a, b), b)

    def test_05_both_subnormal(self):
        facts, _ = self.load("05_")
        self.assertLess(max(facts["A"].values()), 1)
        self.assertLess(max(facts["B"].values()), 1)

    def test_06_both_normal(self):
        facts, _ = self.load("06_")
        self.assertEqual(max(facts["A"].values()), 1)
        self.assertEqual(max(facts["B"].values()), 1)

    def test_07_normal_premise_subnormal_conclusion(self):
        facts, _ = self.load("07_")
        self.assertEqual(max(facts["A"].values()), 1)
        self.assertLess(max(facts["B"].values()), 1)

    def test_08_q6_needs_normal_a_prime(self):
        facts, _ = self.load("08_")
        a, b, c = facts["A"], facts["B"], facts["C"]
        self.assertLess(max(a.values()), 1)
        self.assertEqual(max(b.values()), 1)
        self.assertNotEqual(L.infer(a, a, b), b)     # A' = A не даёт B
        self.assertEqual(L.infer(c, a, b), b)        # нормальное A' даёт B

    def test_09_counterexample(self):
        facts, _ = self.load("09_")
        a, b, c = facts["A"], facts["B"], facts["C"]
        self.assertEqual(max(c.values()), 1)         # A' нормальное
        r = L.infer(c, a, b)
        self.assertEqual(r, S({"y1": "0.4", "y2": "0.2"}))
        self.assertLess(max(r.values()), 1)          # а B' не нормальное

    def test_11_decay_chain(self):
        facts, rules = self.load("11_")
        L.run_inference(facts, rules)
        self.assertEqual(len(facts), 12)

    def test_12_exact_decimals(self):
        facts, _ = self.load("12_")
        a, b, c = facts["A"], facts["B"], facts["C"]
        self.assertEqual(L.infer(c, a, b), S({"y": "0"}))
        self.assertEqual(L.infer(a, a, b), b)

    def test_13_big_sets(self):
        facts, rules = self.load("13_")
        self.assertEqual(len(facts["A"]), 20)
        steps, truncated = L.run_inference(facts, rules)
        self.assertFalse(truncated)
        self.assertGreater(len(steps), 0)


# ---------------------------------------------------------------------------
# 9. Консольный диалог
# ---------------------------------------------------------------------------
class TestDialogHelpers(unittest.TestCase):
    def ask(self, inputs):
        it = iter(inputs)
        with mock.patch("builtins.input", lambda p="": next(it)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            result = L.ask_yes_no("? ")
        return result, out.getvalue()

    def test_yes_variants(self):
        for word in ["да", "Да", " ДА ", "д", "y", "Yes"]:
            self.assertTrue(self.ask([word])[0], word)

    def test_no_variants(self):
        for word in ["нет", "Нет", "н", "n", "NO"]:
            self.assertFalse(self.ask([word])[0], word)

    def test_retry_on_wrong_answer(self):
        result, out = self.ask(["может", "", "1", "да"])
        self.assertTrue(result)
        self.assertEqual(out.count("Ошибка: ответьте 'да' или 'нет'"), 3)


class TestDialog(unittest.TestCase):
    MANUAL_OK = ["1",
                 "A = {<x1, 0.7>, <x2, 1>}",
                 "B = {<y1, 1>, <y3, 0.5>, <y2, 0.4>}",
                 "C = {<x1, 0.9>, <x2, 0.5>}", "",
                 "A ~> B", "", "нет"]

    def test_manual_input_success(self):
        code, out = run_dialog(self.MANUAL_OK)
        self.assertEqual(code, 0)
        self.assertIn("Принято: A = {<x1, 0.7>, <x2, 1>}  [нормальное]", out)
        self.assertIn("Принято: A ~> B", out)
        self.assertIn("I4 = C /~\\ (A~>B) = {<y1, 0.9>, <y3, 0.7>, <y2, 0.6>}",
                      out)
        self.assertIn("Матрица импликации Лукасевича A ~> B", out)

    def test_manual_input_retry_after_every_error(self):
        code, out = run_dialog([
            "1",
            "A = {<x1, 0.7>, <x2, 1>",             # скобка не закрыта
            "A = {<x1, 0.7>, <x2, 1>}",
            "B = {<y1, 1>, <y2, 0,4>}",            # десятичная запятая
            "B = {<y1, 1>, <y2, 1.5>}",            # вне [0, 1]
            "B = {<y1, 1>, <y2, 0.4>}",
            "A = {<x, 1>}",                        # повтор имени
            "",
            "A -> B",                              # неверная импликация
            "A ~> Z",                              # нет множества
            "A ~> B",
            "A ~> B",                              # повтор правила
            "",
            "нет"])
        self.assertEqual(code, 0)
        for text in ["скобка '{' не закрыта", "лишняя запятая",
                     "вне отрезка [0, 1]", "уже определено",
                     "найдено '->'", "'Z' не определено", "уже введено"]:
            self.assertIn(text, out)
        self.assertEqual(out.count("Повторите ввод."), 7)
        self.assertIn("^", out)                    # стрелка под символом
        self.assertIn("Результат прямого нечёткого вывода", out)

    def test_cannot_finish_without_facts_or_rules(self):
        code, out = run_dialog(["1", "", "", "A = {<x,1>}", "B = {<y,1>}", "",
                                "", "A ~> B", "", "нет"])
        self.assertIn("нужно ввести хотя бы 1 нечёткое множество", out)
        self.assertIn("нужно ввести хотя бы 1 правило", out)
        self.assertIn("Результат прямого нечёткого вывода", out)

    def test_menu_invalid_choice(self):
        code, out = run_dialog(["9", "", "abc", "0"])
        self.assertEqual(out.count("Ошибка: введите 0, 1, 2 или 3."), 3)
        self.assertEqual(code, 0)

    def test_exit_from_menu(self):
        code, out = run_dialog(["0"])
        self.assertEqual(code, 0)
        self.assertNotIn("Результат", out)

    def test_choose_kb_by_number(self):
        code, out = run_dialog(["2", "abc", "0", "999", "-1", "1", "нет"])
        n = len(L.list_kb_files())
        self.assertEqual(out.count(f"введите число от 1 до {n}"), 4)
        self.assertIn("База знаний загружена.", out)
        self.assertIn("I4 = C /~\\ (A~>B) = {<y1, 0.9>, <y3, 0.7>, <y2, 0.6>}",
                      out)

    def test_choose_kb_back_to_menu(self):
        code, out = run_dialog(["2", "", "0"])
        self.assertIn("Готовые базы знаний:", out)
        self.assertEqual(out.count("Как задать базу знаний?"), 2)

    def test_kb_with_errors_is_reported_and_not_run(self):
        number = [os.path.basename(p) for p in L.list_kb_files()].index(
            os.path.basename(kb_path("99_"))) + 1
        code, out = run_dialog(["2", str(number), "", "0"])
        self.assertIn("В файле найдено ошибок: 6", out)
        self.assertIn("Строка 3:", out)
        self.assertIn("Строка 10:", out)
        self.assertNotIn("Результат прямого", out)

    def test_load_by_path(self):
        code, out = run_dialog(["3", "", "0"])        # пустой путь - назад
        self.assertEqual(out.count("Как задать базу знаний?"), 2)
        path = kb_path("12_")
        code, out = run_dialog(["3", "/no/such/file.txt", f'"{path}"', "нет"])
        self.assertIn("не найден", out)
        self.assertIn("I4 = C /~\\ (A~>B) = {<y, 0>}", out)

    def test_run_twice(self):
        path = kb_path("12_")
        code, out = run_dialog(["3", path, "да", "3", path, "нет"])
        self.assertEqual(out.count("Результат прямого нечёткого вывода"), 2)

    def test_eof_interrupts_gracefully(self):
        code, out = run_dialog(["1", "A = {<x,1>}"])   # дальше ввода нет
        self.assertEqual(code, 0)
        self.assertIn("Ввод прерван", out)

    def test_ctrl_c_interrupts_gracefully(self):
        buf = io.StringIO()
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt), \
                contextlib.redirect_stdout(buf):
            code = L.main()
        self.assertEqual(code, 0)
        self.assertIn("Ввод прерван", buf.getvalue())

    def test_truncation_message(self):
        path = kb_path("11_")
        with mock.patch.object(L, "MAX_FACTS", 5):
            code, out = run_dialog(["3", path, "нет"])
        self.assertIn("достигнут предел в 5 множеств", out)

    def test_choose_from_empty_folder(self):
        with mock.patch.object(L, "list_kb_files", lambda: []):
            code, out = run_dialog(["2", "0"])
        self.assertIn("нет файлов баз знаний", out)


class TestEndToEnd(unittest.TestCase):
    """Запуск программы как отдельного процесса (python lab1_variant3.py)."""

    def run_program(self, text):
        import subprocess
        import sys
        here = os.path.dirname(os.path.abspath(L.__file__))
        return subprocess.run([sys.executable, os.path.join(here,
                               "lab1_variant3.py")], input=text, text=True,
                              capture_output=True, encoding="utf-8",
                              timeout=30)

    def test_exit_immediately(self):
        r = self.run_program("0\n")
        self.assertEqual(r.returncode, 0)
        self.assertIn("Прямой нечёткий логический вывод", r.stdout)
        self.assertEqual(r.stderr, "")

    def test_full_session_from_knowledge_base(self):
        r = self.run_program("2\n1\nнет\n")
        self.assertEqual(r.returncode, 0)
        self.assertIn("I4 = C /~\\ (A~>B) = {<y1, 0.9>, <y3, 0.7>, <y2, 0.6>}",
                      r.stdout)
        self.assertEqual(r.stderr, "")

    def test_input_closed_without_traceback(self):
        r = self.run_program("1\nA = {<x,1>}\n")      # ввод оборвался
        self.assertEqual(r.returncode, 0)
        self.assertIn("Ввод прерван", r.stdout)
        self.assertNotIn("Traceback", r.stderr)


# ---------------------------------------------------------------------------
# 10. Производительность
# ---------------------------------------------------------------------------
def best_time(func, repeat=3):
    """Лучшее из нескольких измерений в секундах [13]."""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - t0)
    return best


def make_set(prefix, n, seed):
    rnd = random.Random(seed)
    return {f"{prefix}{i}": F(rnd.randint(0, 100), 100) for i in range(n)}


def decay_text(step_percent):
    """База знаний с цепочкой из 100/step - 1 новых множеств (шаг 0.0x)."""
    return (f"A = {{<x1, 0.5>, <x2, {step_percent / 100:g}>, <x3, 0.5>}}\n"
            "B = {<x1, 0>, <x2, 0>, <x3, 0>}\n"
            "C = {<x1, 1>, <x2, 1>, <x3, 1>}\nA ~> B\n")


class TestPerformance(unittest.TestCase):
    """Скорость вычислений. Лимиты намеренно щедрые (для медленных машин),
    итоговая таблица замеров печатается после прогона класса."""

    RESULTS = []        # строки итоговой таблицы замеров

    @classmethod
    def tearDownClass(cls):
        """Печать итоговой таблицы замеров (видна и без ключа -v)."""
        if cls.RESULTS:
            width = max(len(r[0]) for r in cls.RESULTS)
            print("\n\nЗамеры производительности:")
            print(f"  {'проверка':<{width}}  {'результат':>16}  "
                  f"{'лимит':>12}")
            for name, value, limit in cls.RESULTS:
                print(f"  {name:<{width}}  {value:>16}  {limit:>12}")

    def record(self, name, value_text, limit_text):
        TestPerformance.RESULTS.append((name, value_text, limit_text))

    def check(self, name, seconds, limit):
        """Время не должно превышать limit секунд (с учётом PERF)."""
        limit *= PERF
        self.record(name, f"{seconds * 1000:.1f} мс", f"{limit * 1000:.0f} мс")
        self.assertLess(seconds, limit, f"{name}: {seconds:.3f} с > {limit} с")

    def test_operations_throughput(self):
        vals = [F(i, 100) for i in range(101)]
        pairs = [(a, b) for a in vals[::10] for b in vals[::10]] * 200   # 24200

        def work():
            for a, b in pairs:
                L.t_norm(a, b)
                L.implication(a, b)
        t = best_time(work)
        self.check(f"{2 * len(pairs)} вызовов t_norm/implication", t, 2.0)
        self.record("  пропускная способность операций",
                    f"{2 * len(pairs) / t:,.0f} оп/с", "-")

    def test_infer_100x100(self):
        a, a1, b = make_set("x", 100, 1), make_set("x", 100, 2), \
            make_set("y", 100, 3)
        t = best_time(lambda: L.infer(a1, a, b))
        self.check("infer, носители 100 x 100 (10 000 пар)", t, 1.0)

    def test_infer_300x300(self):
        a, a1, b = make_set("x", 300, 1), make_set("x", 300, 2), \
            make_set("y", 300, 3)
        t = best_time(lambda: L.infer(a1, a, b), repeat=2)
        self.check("infer, носители 300 x 300 (90 000 пар)", t, 5.0)

    def test_infer_scales_quadratically(self):
        """Удвоение носителей должно давать ~4x времени (O(n*m)), а не хуже."""
        def timing(n):
            a, a1, b = make_set("x", n, 1), make_set("x", n, 2), \
                make_set("y", n, 3)
            return best_time(lambda: L.infer(a1, a, b), repeat=5)
        t1, t2 = timing(60), timing(120)
        ratio = t2 / t1
        self.record("рост времени при удвоении n (идеал 4x)",
                    f"{ratio:.2f}x", "8x")
        self.assertLess(ratio, 8 * max(1, PERF))

    def test_decay_chain_100_steps(self):
        facts, rules = L.parse_kb(decay_text(1))       # 99 новых множеств

        def work():
            f = {k: dict(v) for k, v in facts.items()}
            steps, tr = L.run_inference(f, rules)
            self.assertEqual(len(f), 3 + 99)
            self.assertFalse(tr)
        self.check("вывод: цепочка из 99 новых множеств", best_time(work), 2.0)

    def test_decay_chain_500_steps(self):
        facts, rules = L.parse_kb(decay_text(0.2))     # 499 новых множеств
        t0 = time.perf_counter()
        steps, truncated = L.run_inference(facts, rules)
        t = time.perf_counter() - t0
        self.assertEqual(len(facts), 3 + 499)
        self.assertFalse(truncated)
        self.check("вывод: цепочка из 499 новых множеств", t, 5.0)

    def test_inference_is_linear_in_facts_count(self):
        """Очередь фактов: 500 шагов не дороже ~5x от 100 шагов (идеал 5)."""
        def timing(step):
            def work():
                f, r = L.parse_kb(decay_text(step))
                L.run_inference(f, r)
            return best_time(work, repeat=3)
        t_small, t_big = timing(1), timing(0.2)
        ratio = t_big / t_small
        self.record("время 500 шагов / время 100 шагов (идеал 5x)",
                    f"{ratio:.2f}x", "15x")
        self.assertLess(ratio, 15 * max(1, PERF))

    def test_big_knowledge_base_file(self):
        def work():
            f, r = L.load_kb(kb_path("13_"))
            L.run_inference(f, r)
        self.check("файл 13_big_20_elements: чтение + вывод",
                   best_time(work), 1.0)

    def test_parse_large_text(self):
        lines = []
        for i in range(2000):
            els = ", ".join(f"<e{j}, {((i + j) % 101) / 100:g}>"
                            for j in range(5))
            lines.append(f"S{i} = {{{els}}}")
        lines += [f"S{i} ~> S{i + 1}" for i in range(500)]
        text = "\n".join(lines)
        t = best_time(lambda: L.parse_kb(text))
        self.check("разбор БЗ: 2000 фактов + 500 правил", t, 3.0)

    def test_many_rules_over_same_support(self):
        """Много множеств и правил над одним носителем: цикл правил."""
        lines = [f"S{i} = {{<a, {(i * 7 % 101) / 100:g}>, "
                 f"<b, {(i * 13 % 101) / 100:g}>}}" for i in range(15)]
        lines += [f"S{i} ~> S{(i + 1) % 15}" for i in range(15)]
        text = "\n".join(lines)

        def work():
            f, r = L.parse_kb(text)
            L.run_inference(f, r)
        self.check("15 множеств, 15 правил по циклу", best_time(work), 5.0)

    def test_memory_usage(self):
        facts, rules = L.parse_kb(decay_text(0.2))
        tracemalloc.start()
        try:
            L.run_inference(facts, rules)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        mb = peak / 1024 / 1024
        self.record("пик памяти, цепочка 499 множеств",
                    f"{mb:.2f} МБ", "30 МБ")
        self.assertLess(mb, 30)


if __name__ == "__main__":
    unittest.main(verbosity=1)

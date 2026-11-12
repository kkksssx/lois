# Лабораторная работа 1 по дисциплине ЛОИС
# Выполнена студентками группы 421702 БГУИР:
#   Адамович Ксения Витальевна, Басак Юлия Павловна, Вегера Мария Павловна
#
# Группа: 421702
# Вариант: 3 (треугольная норма граничного произведения и
#             нечёткая импликация Лукасевича)
# Тема: Программирование операций логического вывода прикладных и
#       неклассических логик
# Цель: Приобрести навыки разработки и программирования прикладных систем
#       логического вывода, включая системы неклассического логического
#       вывода
#
# Задание варианта 3: реализовать прямой нечёткий логический вывод,
#   используя треугольную норму граничного произведения и нечёткую
#   импликацию Лукасевича.
#
# Назначение файла: консольная программа. Базу знаний (нечёткие множества -
#   факты, и правила вида A ~> B) можно:
#     1) ввести вручную в консоли;
#     2) выбрать готовый тестовый вариант из папки knowledge_base;
#     3) загрузить из своего текстового файла.
#   После этого выполняется прямой нечёткий вывод до тех пор, пока
#   появляются новые множества. Любой ввод и любой файл проверяются; при
#   ошибке выводится сообщение (в консольном вводе - с повтором ввода).
#
# Проверки ввода (каждая строка проверяется по шагам, ошибка указывается
#   сообщением и стрелкой ^ под проблемным символом):
#     1) допустимые символы (латинские буквы, цифры, _ { } < > ( ) , . = ~ - +);
#     2) парность и порядок скобок, их вложенность:
#          { } - ровно одна пара, только в факте;
#          < > - только внутри { }, без вложенности;
#          ( ) - только после имени предиката, внутри - имя переменной;
#     3) структура: имя = {<элемент, степень>, ...}  и  имя ~> имя;
#     4) математика: степень - число из отрезка [0, 1], десятичная точка,
#        элементы множества не повторяются, множество не пусто;
#     5) логика базы знаний: имена не повторяются, правило ссылается только
#        на определённые множества, правила не повторяются.
#
# Формат файла базы знаний (формат из [1], п. "Формат базы знаний"):
#     # комментарий            - строки с # или // и пустые строки игнорируются
#     A = {<x1, 0.7>, <x2, 1>}  - факт
#     A(x) ~> B(y)              - правило (допустимо и A ~> B)
#   Порядок строк любой: правила могут идти раньше фактов.
#
# Источники (номера [n] используются в комментариях ниже):
#   [1] Голенков В.В., Ивашенко В.П., Колб Д.Г., Уваров К.А. Логические
#       основы интеллектуальных систем. Практикум: учеб.-метод. пособие. -
#       Минск: БГУИР, 2011. (постановка задачи, правило вывода, формат БЗ)
#   [2] Блюмин С.Л., Шуйкова И.А., Сараев П.В., Черпаков И.В. Нечеткая
#       логика: алгебраические основы и приложения. - Липецк: ЛЭГИ, 2002.
#       (нечёткие множества, нормальность, треугольные нормы, импликации)
#   [3] Иванов В.К. Нечеткие множества и нечеткая логика. (введение в теорию
#       нечетких множеств и логики)
#   [4] Klir G.J., Yuan B. Fuzzy Sets and Fuzzy Logic: Theory and
#       Applications. - Prentice Hall, 1995. (t-нормы; t-норма и импликация
#       Лукасевича)
#   [5] Zadeh L.A. Fuzzy sets // Information and Control. - 1965. - Vol. 8,
#       No. 3. - P. 338-353. (нечёткое множество, функция принадлежности)
#   [6] Zadeh L.A. Outline of a new approach to the analysis of complex
#       systems and decision processes // IEEE Trans. on Systems, Man and
#       Cybernetics. - 1973. - Vol. SMC-3, No. 1. - P. 28-44.
#       (композиционное правило вывода)
#   [7] Python 3 Documentation, модуль fractions (точная арифметика):
#       https://docs.python.org/3/library/fractions.html
#   [8] Python 3 Documentation, модуль re (регулярные выражения):
#       https://docs.python.org/3/library/re.html
#   [9] Python 3 Documentation, модуль decimal (вывод точных дробей):
#       https://docs.python.org/3/library/decimal.html
#   [10] Python 3 Documentation, модули string и os.path:
#       https://docs.python.org/3/library/string.html
#       https://docs.python.org/3/library/os.path.html
#
# Правило вывода [1], [6]:   {A', A ~> B} |~ {B'}
#     B'(y) = sup_x ( A'(x) /~\ (A(x) ~> B(y)) )
# где (формулы t-нормы и импликации Лукасевича - [2], [4])
#     a /~\ b = max(0, a + b - 1)    - граничное произведение
#     a ~> b  = min(1, 1 - a + b)    - импликация Лукасевича
#
# Структуры данных:
#     словарь   facts  {имя множества: {элемент: степень принадлежности}}
#     список    rules  [(имя посылки, имя заключения), ...]
#     множество (set)  уже выведенные (факт, правило) и пр.
#     кортеж    пара (посылка, заключение) в списке правил

import os
import re
import string
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

# Степени принадлежности хранятся как точные дроби (Fraction) [7]: так
# сравнение a <= b в импликации и сравнение множеств не страдает от ошибок
# округления чисел с плавающей точкой. Точность Decimal [9] нужна только для вывода.
getcontext().prec = 100

ZERO = Fraction(0)
ONE = Fraction(1)

# Предел числа множеств в базе знаний (защита от слишком длинного вывода).
MAX_FACTS = 1000
# Предельный размер файла базы знаний (байт).
MAX_KB_BYTES = 1_000_000
# Папка с готовыми тестовыми базами знаний рядом с программой [10].
KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")

# --- Регулярные выражения и константы для разбора ввода [8] ----------------
# Имя: латинская буква, затем буквы/цифры/подчёркивания.
NAME = r"[A-Za-z][A-Za-z0-9_]*"
# Имя предиката с необязательной переменной: A  или  A(x)
PRED_RE = re.compile(rf"^({NAME})(?:\(\s*{NAME}\s*\))?$")
# Имя элемента носителя (допускаются и цифры в начале: 1, 2, x1).
ELEMENT_RE = re.compile(r"^[A-Za-z0-9_]+$")
# Запись числа: 1, 0.5, 0.25 (знак допускается, чтобы выдать понятное
# сообщение о выходе за границы [0, 1]).
NUMBER_RE = re.compile(r"^[+-]?\d+(\.\d+)?$")
# Допустимые символы строки ввода [10].
ALLOWED_CHARS = set(string.ascii_letters + string.digits + "_{}<>(),.=~+- \t")
# Соответствие закрывающих и открывающих скобок.
OPENING = {")": "(", "}": "{", ">": "<"}
CLOSING = {"(": ")", "{": "}", "<": ">"}


class InputError(Exception):
    """Ошибка введённых данных. pos - позиция символа в строке (с нуля)."""

    def __init__(self, message, pos=None):
        super().__init__(message)
        self.pos = pos


class UnknownSetError(InputError):
    """Правило ссылается на множество, которое не определено."""

    def __init__(self, name):
        super().__init__(f"множество '{name}' не определено "
                         f"(нет факта с таким именем)")
        self.name = name


class KBError(Exception):
    """Ошибки в файле базы знаний: problems = [(строка, текст, InputError)]."""

    def __init__(self, problems):
        super().__init__(f"найдено ошибок: {len(problems)}")
        self.problems = problems


# ===========================================================================
# 1. Математическая часть
# ===========================================================================
def t_norm(a, b):
    """Треугольная норма граничного произведения: T(a, b) = max(0, a+b-1).

    Это t-норма Лукасевича, см. [2], [4].
    """
    return max(ZERO, a + b - ONE)


def implication(a, b):
    """Нечёткая импликация Лукасевича: I(a, b) = min(1, 1 - a + b) [2], [4].

    Эквивалентно: 1, если a <= b, иначе 1 - a + b.
    """
    return min(ONE, ONE - a + b)


def infer(a_prime, a, b):
    """Один шаг прямого вывода по правилу A ~> B для факта A' [1], [6].

    B'(y) = sup_x T(A'(x), I(A(x), B(y))) для каждого y из носителя B.
    Предусловие: носители A' и A совпадают (проверяет вызывающий код),
    множества непустые, поэтому sup равен максимуму по конечному набору.
    """
    return {
        y: max(t_norm(a_prime[x], implication(a[x], b_y)) for x in a)
        for y, b_y in b.items()
    }


# ===========================================================================
# 2. Проверка и разбор введённых строк (формат - по [1])
# ===========================================================================
def check_characters(line):
    """Шаг 1. Все символы строки должны быть допустимыми."""
    for i, ch in enumerate(line):
        if ch in ALLOWED_CHARS:
            continue
        if ch in "[]":
            hint = ("квадратные скобки не используются: множество - в "
                    "фигурных {}, пара - в угловых <>")
        elif ch in "–—−":
            hint = "это не обычный минус/дефис; степень должна быть от 0 до 1"
        elif ch in "→⇒":
            hint = "импликация записывается как '~>'"
        elif ch in ";:/\\|":
            hint = "разделитель пар и элементов - только запятая"
        elif ch in "\"'«»“”‘’":
            hint = "кавычки не используются"
        elif ch.isalpha():
            hint = ("допустимы только латинские буквы (возможно, "
                    "введена кириллица)")
        else:
            hint = ("допустимы латинские буквы, цифры, _ { } < > ( ) , . "
                    "= ~ + -")
        raise InputError(f"недопустимый символ '{ch}': {hint}", i)


def check_brackets(text, is_fact):
    """Шаг 2. Парность, порядок и вложенность скобок.

    Стек хранит открытые скобки с позициями. Дополнительно проверяется
    допустимое место каждого вида скобок (см. описание в шапке файла).
    """
    stack = []                # [(скобка, позиция)]
    braces_closed = False     # уже была закрыта пара { }
    for i, ch in enumerate(text):
        if ch in CLOSING:                              # открывающая скобка
            if ch in "{<" and not is_fact:
                raise InputError(f"символ '{ch}' допустим только в факте, "
                                 f"в правиле его быть не должно", i)
            if ch == "{":
                if stack:
                    raise InputError("фигурные скобки не могут находиться "
                                     "внутри других скобок", i)
                if braces_closed:
                    raise InputError("в факте должна быть только одна пара "
                                     "фигурных скобок", i)
            elif ch == "<":
                if not stack or stack[-1][0] != "{":
                    raise InputError("угловые скобки <...> допустимы только "
                                     "внутри {...} и не могут быть "
                                     "вложенными", i)
            elif stack:                                # круглая скобка
                raise InputError("круглые скобки допустимы только после "
                                 "имени предиката, например A(x)", i)
            stack.append((ch, i))
        elif ch in OPENING:                            # закрывающая скобка
            if not stack:
                raise InputError(f"лишняя закрывающая скобка '{ch}' "
                                 f"(нет парной открывающей)", i)
            opened, j = stack.pop()
            if opened != OPENING[ch]:
                raise InputError(
                    f"скобка '{opened}' (позиция {j + 1}) закрыта скобкой "
                    f"'{ch}', а ожидалась '{CLOSING[opened]}'", i)
            if ch == "}":
                braces_closed = True
    if stack:
        opened, j = stack[-1]
        raise InputError(f"скобка '{opened}' не закрыта, не хватает "
                         f"'{CLOSING[opened]}'", j)
    # Внутри круглых скобок - имя переменной: A(x), а не A() или A(1+2)
    for m in re.finditer(r"\(([^()]*)\)", text):
        if not re.fullmatch(NAME, m.group(1).strip()):
            raise InputError("в круглых скобках должно стоять имя "
                             "переменной (латинская буква, затем буквы/цифры), "
                             "например A(x)", m.start())


def parse_predicate_name(text, where, pos):
    """Имя предиката A или A(x) -> 'A'. Иначе InputError."""
    t = text.strip()
    if not t:
        raise InputError(f"{where} не указано имя множества", pos)
    m = PRED_RE.match(t)
    if not m:
        raise InputError(f"{where} ожидалось имя множества (латинская буква, "
                         f"затем буквы/цифры/_), возможно с переменной: A или "
                         f"A(x); найдено '{t}'", pos)
    return m.group(1)


def parse_degree(text, pos):
    """Шаг 4. Степень принадлежности: число из [0, 1] -> Fraction [5], [7]."""
    if not text:
        raise InputError("в паре не указана степень принадлежности", pos)
    if not NUMBER_RE.match(text):
        raise InputError(f"'{text}' не является числом: нужна десятичная "
                         f"дробь через точку от 0 до 1, например 0.5", pos)
    value = Fraction(text)
    if not ZERO <= value <= ONE:
        raise InputError(f"степень принадлежности {text} вне отрезка [0, 1]",
                         pos)
    return value


def parse_pair(content, pos):
    """Содержимое одной пары <...>: 'элемент, степень' -> (элемент, Fraction)."""
    parts = content.split(",")
    if len(parts) < 2:
        raise InputError("в паре нет запятой между элементом и степенью: "
                         "нужно <элемент, степень>", pos)
    if len(parts) > 2:
        raise InputError("в паре лишняя запятая; десятичную дробь пишите "
                         "через точку (0.5, а не 0,5)", pos)
    element, degree = parts[0].strip(), parts[1].strip()
    if not element:
        raise InputError("в паре не указан элемент", pos)
    if not ELEMENT_RE.match(element):
        raise InputError(f"недопустимое имя элемента '{element}': "
                         f"латинские буквы, цифры и _", pos)
    return element, parse_degree(degree, pos)


def parse_set(body, base):
    """Разбирает содержимое {...} -> словарь {элемент: степень}.

    base - позиция начала body в исходной строке (для указания ошибки).
    Скобки к этому моменту уже проверены: <...> не вложены и парные.
    """
    if not body.strip():
        raise InputError("нечёткое множество не может быть пустым", base)
    groups = list(re.finditer(r"<([^<>]*)>", body))
    if not groups:
        raise InputError("в множестве нет ни одной пары <элемент, степень>",
                         base)
    result = {}
    prev_end = 0
    for k, m in enumerate(groups):
        gap = body[prev_end:m.start()].strip()      # текст между парами
        if k == 0 and gap:
            what = ("лишняя запятая в начале" if gap == ","
                    else f"лишний текст '{gap}' перед первой парой")
            raise InputError(what, base + prev_end)
        if k > 0 and gap != ",":
            what = ("между парами нет запятой" if not gap
                    else f"между парами должна быть одна запятая, "
                         f"найдено '{gap}'")
            raise InputError(what, base + m.start())
        element, degree = parse_pair(m.group(1), base + m.start())
        if element in result:
            raise InputError(f"элемент '{element}' повторяется в множестве "
                             f"(носитель - множество без повторов)",
                             base + m.start())
        result[element] = degree
        prev_end = m.end()
    tail = body[prev_end:].strip()
    if tail:
        what = ("лишняя запятая в конце списка пар" if tail == ","
                else f"лишний текст '{tail}' после последней пары")
        raise InputError(what, base + prev_end)
    return result


def parse_fact(line, facts):
    """Проверяет и разбирает факт 'A = {...}'. Возвращает (имя, множество)."""
    check_characters(line)                                   # шаг 1
    if "~" in line:
        raise InputError("символ '~' допустим только в правиле (A ~> B); "
                         "правила вводятся после фактов - закончите ввод "
                         "фактов пустой строкой", line.index("~"))
    check_brackets(line, is_fact=True)                       # шаг 2
    if "=" not in line:
        raise InputError("нет знака '=': нужно A = {<x1, 0.7>, <x2, 1>}")
    if line.count("=") > 1:
        raise InputError("в факте должен быть ровно один знак '='",
                         line.index("=", line.index("=") + 1))
    eq = line.index("=")                                     # шаг 3
    name = parse_predicate_name(line[:eq], "слева от '='", 0)
    body = line[eq + 1:]
    stripped = body.strip()
    first = eq + 1 + (len(body) - len(body.lstrip()))
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise InputError("справа от '=' ожидается множество в фигурных "
                         "скобках: {<элемент, степень>, ...}", first)
    if name in facts:                                        # шаг 5
        raise InputError(f"множество '{name}' уже определено", 0)
    return name, parse_set(stripped[1:-1], first + 1)        # шаг 4


def parse_rule(line, facts, rules):
    """Проверяет и разбирает правило 'A ~> B'. Возвращает кортеж (A, B)."""
    check_characters(line)                                   # шаг 1
    n_impl = line.count("~>")
    if n_impl == 0:
        hint = ""
        for wrong in ("->", "=>", "-->"):
            if wrong in line:
                hint = f" (найдено '{wrong}', импликация пишется как '~>')"
        raise InputError("нет знака импликации '~>'" + hint)
    if n_impl > 1:
        raise InputError("в правиле должна быть ровно одна импликация '~>'",
                         line.index("~>", line.index("~>") + 2))
    # убираем '~>' (сохраняя позиции), чтобы '>' не считалась скобкой
    masked = line.replace("~>", "  ")
    if "~" in masked:
        raise InputError("символ '~' допустим только в составе '~>'",
                         masked.index("~"))
    for i, ch in enumerate(masked):
        if ch in "={}<>,.":
            raise InputError(f"символ '{ch}' недопустим в правиле: оно "
                             f"имеет вид A ~> B", i)
    check_brackets(masked, is_fact=False)                    # шаг 2
    cut = line.index("~>")                                   # шаг 3
    a = parse_predicate_name(line[:cut], "слева от '~>'", 0)
    b = parse_predicate_name(line[cut + 2:], "справа от '~>'", cut + 2)
    for name in (a, b):                                      # шаг 5
        if name not in facts:
            raise UnknownSetError(name)
    if (a, b) in rules:
        raise InputError(f"правило {a} ~> {b} уже введено")
    return a, b


# ===========================================================================
# 3. База знаний из файла
# ===========================================================================
def parse_kb(text):
    """Разбирает текст базы знаний -> (facts, rules).

    Сначала обрабатываются все факты, затем правила (поэтому правило может
    стоять в файле раньше факта). Все ошибки собираются и возвращаются
    сразу одним исключением KBError с номерами строк.
    """
    facts, rules, problems = {}, [], []
    broken = set()           # имена фактов, строки которых содержат ошибки
    rule_lines = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if "=" not in line:                  # нет '=' - это правило
            rule_lines.append((lineno, line))
            continue
        try:
            name, s = parse_fact(line, facts)
            facts[name] = s
        except InputError as e:
            problems.append((lineno, line, e))
            m = re.match(rf"\s*({NAME})", line)
            if m and m.group(1) not in facts:
                broken.add(m.group(1))
    for lineno, line in rule_lines:
        try:
            rules.append(parse_rule(line, facts, rules))
        except UnknownSetError as e:
            if e.name not in broken:         # иначе ошибка уже показана
                problems.append((lineno, line, e))
        except InputError as e:
            problems.append((lineno, line, e))
    if not problems:
        if not facts:
            problems.append((None, "", InputError("в базе знаний нет ни "
                                                  "одного факта")))
        elif not rules:
            problems.append((None, "", InputError("в базе знаний нет ни "
                                                  "одного правила")))
    if problems:
        problems.sort(key=lambda p: p[0] or 0)
        raise KBError(problems)
    return facts, rules


def read_text_file(path):
    """Читает текстовый файл (UTF-8) с понятными сообщениями об ошибках."""
    try:
        if os.path.getsize(path) > MAX_KB_BYTES:
            raise InputError(f"файл '{path}' слишком большой "
                             f"(больше {MAX_KB_BYTES} байт)")
        with open(path, "r", encoding="utf-8-sig") as f:
            text = f.read()
    except FileNotFoundError:
        raise InputError(f"файл '{path}' не найден")
    except IsADirectoryError:
        raise InputError(f"'{path}' - это папка, а не файл")
    except PermissionError:
        raise InputError(f"нет прав на чтение файла '{path}'")
    except UnicodeDecodeError:
        raise InputError(f"файл '{path}' должен быть в кодировке UTF-8")
    except OSError as e:
        raise InputError(f"не удалось прочитать файл '{path}': {e}")
    if not text.strip():
        raise InputError(f"файл '{path}' пуст")
    return text


def load_kb(path):
    """Загружает и проверяет базу знаний из файла -> (facts, rules)."""
    return parse_kb(read_text_file(path))


def list_kb_files(directory=KB_DIR):
    """Список .txt-файлов готовых тестовых баз знаний (отсортирован)."""
    try:
        names = sorted(n for n in os.listdir(directory)
                       if n.lower().endswith(".txt"))
    except OSError:
        return []
    return [os.path.join(directory, n) for n in names]


# ===========================================================================
# 4. Вывод на экран
# ===========================================================================
def fmt(q):
    """Точная дробь -> десятичная запись без лишних нулей (0.5, 1, 0) [9]."""
    s = format(Decimal(q.numerator) / Decimal(q.denominator), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def set_to_str(s):
    """Нечёткое множество -> строка {<x1, 0.7>, <x2, 1>}."""
    return "{" + ", ".join(f"<{x}, {fmt(m)}>" for x, m in s.items()) + "}"


def kind(s):
    """Нормальное множество содержит элемент со степенью 1 [2]."""
    return "нормальное" if max(s.values()) == ONE else "субнормальное"


def print_implication_matrix(a_name, b_name, a, b):
    """Печатает матрицу импликации R(x, y) = A(x) ~> B(y)."""
    print(f"Матрица импликации Лукасевича {a_name} ~> {b_name} "
          f"(строки - x, столбцы - y):")
    print("      " + "  ".join(f"{y:>6}" for y in b))
    for x, ax in a.items():
        print(f"{x:>5} " + "  ".join(f"{fmt(implication(ax, by)):>6}"
                                      for by in b.values()))
    print()


def print_problem(line, err, lineno=None):
    """Печать одной ошибки: сообщение, строка и стрелка под символом."""
    where = f"Строка {lineno}: " if lineno else ""
    print(f"  {where}{err}.")
    if line and err.pos is not None:
        print("    " + line)
        print("    " + " " * err.pos + "^")


# ===========================================================================
# 5. Прямой нечёткий логический вывод
# ===========================================================================
def run_inference(facts, rules):
    """Выполняет прямой вывод до неподвижной точки.

    Каждый факт (исходный или выведенный) один раз применяется к каждому
    правилу A ~> B, посылка которого имеет тот же носитель (очередь фактов).
    Результат пары (факт, правило) не зависит от других фактов, поэтому
    такой порядок даёт то же замыкание, что и повторные проходы по всем
    правилам [1], но без повторных вычислений: O(F * R * n * m), где F -
    число множеств, R - правил, n и m - размеры носителей.
    Новое множество добавляется в facts под именем I<n>, если множества
    с таким же содержимым ещё нет.

    Возвращает (список строк-шагов, признак усечения по MAX_FACTS).

    Завершение: все значения лежат на сетке 10^-k (k - наибольшее число
    знаков после точки во входных данных), т.к. операции a+b-1 и 1-a+b её
    не покидают; значит, различных множеств конечное число.
    """
    steps = []
    counter = len(facts)      # нумерация новых множеств продолжает исходные
    names = list(facts)       # очередь: имена фактов, ожидающих обработки
    # содержимое множества -> имя; позволяет искать дубликаты за O(1)
    index = {}
    for name, s in facts.items():
        index.setdefault(frozenset(s.items()), name)

    def new_name():
        """Следующее свободное имя I<n>."""
        nonlocal counter
        counter += 1
        while f"I{counter}" in facts:
            counter += 1
        return f"I{counter}"

    pos = 0
    while pos < len(names):                       # очередь растёт по ходу
        f_name = names[pos]
        pos += 1
        f = facts[f_name]
        for a_name, b_name in rules:
            a, b = facts[a_name], facts[b_name]
            if f.keys() != a.keys():              # носители должны совпасть
                continue
            result = infer(f, a, b)
            key = frozenset(result.items())
            same = index.get(key)                 # такое множество уже есть?
            if same is not None:
                # новое множество не нужно, но сообщим о совпадении
                steps.append(f"{f_name} /~\\ ({a_name}~>{b_name}) = "
                             f"{set_to_str(result)}  [совпадает с {same}, "
                             f"новое множество не добавлено]")
                continue
            if len(facts) >= MAX_FACTS:
                return steps, True
            name = new_name()
            facts[name] = result
            index[key] = name
            names.append(name)                    # новый факт - в очередь
            steps.append(f"{name} = {f_name} /~\\ ({a_name}~>{b_name}) = "
                         f"{set_to_str(result)}  [{kind(result)}]")
    return steps, False


# ===========================================================================
# 6. Консольный диалог
# ===========================================================================
def ask_lines(prompt, parser, items, min_count, what):
    """Построчный ввод с проверкой и повтором при ошибке.

    prompt    - приглашение к вводу;
    parser    - функция проверки и разбора строки (бросает InputError);
    items     - структура, куда складываются принятые данные;
    min_count - сколько элементов нужно ввести минимум;
    what      - название вводимых объектов (для сообщений).
    Пустая строка завершает ввод, если введено достаточно элементов.
    """
    while True:
        line = input(prompt).strip()
        if not line:
            if len(items) >= min_count:
                return
            print(f"  Ошибка: нужно ввести хотя бы {min_count} {what}. "
                  f"Повторите ввод.")
            continue
        try:
            parser(line)                       # разбор + сохранение
        except InputError as e:
            print_problem(line, e)
            print("  Повторите ввод.")


def ask_yes_no(prompt):
    """Вопрос да/нет; повторяется, пока ответ не распознан."""
    while True:
        answer = input(prompt).strip().lower()
        if answer in ("да", "д", "y", "yes"):
            return True
        if answer in ("нет", "н", "n", "no"):
            return False
        print("  Ошибка: ответьте 'да' или 'нет'.")


def enter_manually():
    """Ручной ввод фактов и правил. Возвращает (facts, rules)."""
    facts = {}      # {имя: {элемент: степень}}
    rules = []      # [(посылка, заключение)]

    print("\n--- Ввод нечётких множеств (фактов) ---")
    print("Формат: A = {<x1, 0.7>, <x2, 1>}   (степени от 0 до 1)")
    print("Пустая строка - закончить ввод фактов.")

    def add_fact(line):
        name, s = parse_fact(line, facts)
        facts[name] = s
        print(f"  Принято: {name} = {set_to_str(s)}  [{kind(s)}]")

    ask_lines("Факт> ", add_fact, facts, 1, "нечёткое множество")

    print("\n--- Ввод правил ---")
    print("Формат: A ~> B   (имена введённых ранее множеств)")
    print("Пустая строка - закончить ввод правил.")

    def add_rule(line):
        rule = parse_rule(line, facts, rules)
        rules.append(rule)
        print(f"  Принято: {rule[0]} ~> {rule[1]}")

    ask_lines("Правило> ", add_rule, rules, 1, "правило")
    return facts, rules


def print_loaded(facts, rules):
    """Печать загруженной базы знаний."""
    print("\nБаза знаний загружена.")
    print("Факты:")
    for name, s in facts.items():
        print(f"  {name} = {set_to_str(s)}  [{kind(s)}]")
    print("Правила: " + ", ".join(f"{a} ~> {b}" for a, b in rules))


def try_load(path):
    """Загрузка с выводом ошибок. Возвращает (facts, rules) или None."""
    try:
        facts, rules = load_kb(path)
    except InputError as e:
        print(f"  Ошибка: {e}.")
        return None
    except KBError as e:
        print(f"  В файле найдено ошибок: {len(e.problems)}")
        for lineno, line, err in e.problems:
            print_problem(line, err, lineno)
        return None
    print_loaded(facts, rules)
    return facts, rules


def choose_from_kb_folder():
    """Выбор готовой базы знаний по номеру. (facts, rules) или None."""
    files = list_kb_files()
    if not files:
        print(f"  В папке '{KB_DIR}' нет файлов баз знаний.")
        return None
    print("\nГотовые базы знаний:")
    for i, path in enumerate(files, start=1):
        print(f"  {i:>2}. {os.path.basename(path)}")
    while True:
        answer = input("Номер базы знаний (пусто - назад)> ").strip()
        if not answer:
            return None
        if not answer.isdigit() or not 1 <= int(answer) <= len(files):
            print(f"  Ошибка: введите число от 1 до {len(files)}.")
            continue
        loaded = try_load(files[int(answer) - 1])
        if loaded is not None:
            return loaded


def choose_file_by_path():
    """Загрузка базы знаний из файла по пути. (facts, rules) или None."""
    while True:
        path = input("Путь к файлу (пусто - назад)> ").strip().strip("\"'")
        if not path:
            return None
        loaded = try_load(path)
        if loaded is not None:
            return loaded


def choose_source():
    """Главное меню выбора источника базы знаний.

    Возвращает (facts, rules) или None, если выбран выход.
    """
    while True:
        print("\nКак задать базу знаний?")
        print("  1 - ввести вручную")
        print("  2 - выбрать готовый тестовый вариант (папка knowledge_base)")
        print("  3 - загрузить из файла по пути")
        print("  0 - выход")
        choice = input("Ваш выбор> ").strip()
        if choice == "0":
            return None
        if choice == "1":
            return enter_manually()
        if choice == "2":
            loaded = choose_from_kb_folder()
        elif choice == "3":
            loaded = choose_file_by_path()
        else:
            print("  Ошибка: введите 0, 1, 2 или 3.")
            continue
        if loaded is not None:
            return loaded


def solve(facts, rules):
    """Печать матриц импликации, выполнение вывода и печать результата."""
    print()
    for a_name, b_name in rules:
        print_implication_matrix(a_name, b_name, facts[a_name], facts[b_name])
    steps, truncated = run_inference(facts, rules)
    print("Результат прямого нечёткого вывода:")
    for s in steps:
        print("  " + s)
    if truncated:
        print(f"\nВнимание: достигнут предел в {MAX_FACTS} множеств, "
              f"вывод остановлен.")


def main():
    print("Прямой нечёткий логический вывод")
    print("Импликация Лукасевича, треугольная норма - граничное произведение")
    try:
        while True:
            source = choose_source()
            if source is None:
                break
            solve(*source)
            if not ask_yes_no("\nВыполнить ещё один вывод? (да/нет): "):
                break
    except (EOFError, KeyboardInterrupt):
        print("\nВвод прерван. Завершение работы.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

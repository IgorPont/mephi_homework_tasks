"""
Проверки правил обработки метаданных без запуска JVM.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sessions_tasks.big_data.session01.src.data_loader import read_metadata
from sessions_tasks.big_data.session01.src.data_preparation import (
    get_age_group,
    normalize_diagnosis,
    parse_period,
)


class MetadataTests(unittest.TestCase):
    """
    Проверить спорные случаи до запуска полного анализа.
    """

    def test_csv(self):
        """
        Переносы в кавычках не создают новую запись, а ID сохраняет нули.
        """

        # Повторяем особенность источника с пустым последним заголовком
        header = "patientid,folder,filename,age,sex,finding,view,date,modality,\n"

        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"

            # Запятая и перенос внутри кавычек должны остаться в одном поле
            path.write_text(
                header + '001a,x,a.png,,,Normal,PA,2020,X-ray,"a,\nb"\n',
                encoding="utf-8-sig",
            )

            columns, rows = read_metadata(path)

            self.assertEqual(columns[-1], "unnamed_9")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], "001a")
            self.assertIsNone(rows[0][3])
            self.assertEqual(rows[0][-1], "a,\nb")

            # Неверную структуру отклоняем до передачи данных в Spark
            bad_header = header.rstrip() + "age\n"

            for invalid, reason in [
                (header, "нет записей"),
                (header + "1,x\n", "ожидалось 10 полей"),
                ("id,age\n", "Не хватает столбцов"),
                (bad_header, "Повторяющиеся имена"),
            ]:
                with self.subTest(invalid=invalid):
                    path.write_text(invalid, encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, reason):
                        read_metadata(path)

    def test_age(self):
        """
        Проверить обе стороны возрастных границ и недопустимые значения.
        """

        # Ожидаемые границы задаем независимо от констант рабочего модуля
        for low, high, label in [
            (0, 17, "0-17"),
            (18, 34, "18-34"),
            (35, 49, "35-49"),
            (50, 64, "50-64"),
            (65, 120, "65+"),
        ]:
            for age in (low, high):
                self.assertEqual(get_age_group(age), label)

        # Проверяем оба выхода за границы допустимого возраста
        for age in (None, -1, 121):
            self.assertEqual(get_age_group(age), "Не указан")

    def test_period(self):
        """
        Неполные даты сохраняют точность, ошибочные не попадают в тренд.
        """

        # Проверяем точность периода и календарную корректность високосного дня
        for value, expected in [
            ("2020", "2020"),
            ("March 2020", "2020-03"),
            ("03/16/20", "2020-03-16"),
            ("29 Feb 2020", "2020-02-29"),
            ("2019-02-29", None),
            ("January 12", None),
        ]:
            self.assertEqual(parse_period(value), expected)

    def test_diagnosis(self):
        """
        Отделить COVID-19 от других пневмоний и пропуски от нормы.
        """

        # Общая ветка Pneumonia не должна скрывать конкретную метку COVID-19
        for finding, expected in [
            ("Pneumonia/Viral/COVID-19", "COVID-19"),
            ("Pneumonia/Viral", "Другие пневмонии"),
            (None, "Не уточнено"),
            ("Unknown", "Не уточнено"),
            ("No Finding", "Без находок"),
            ("Tuberculosis", "Туберкулез"),
        ]:
            self.assertEqual(normalize_diagnosis(finding), expected)

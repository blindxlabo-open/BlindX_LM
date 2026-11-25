import unittest

from kana2kanji.wiki_readings import Reader


class WikiReadingOverridesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def test_reviewed_readings(self):
        for text, reading in [
            ('時代劇の劇伴', 'じだいげきのげきばん'),
            ('映画の一本に選出', 'えいがのいっぽんにせんしゅつ'),
            ('地位に就く', 'ちいにつく'),
            ('米の穀倉地帯は江戸時代', 'こめのこくそうちたいはえどじだい'),
            ('事業も行っている。', 'じぎょうもおこなっている｡'),
            ('駅へ行っている。', 'えきへいっている｡'),
            ('描き下ろしイラスト', 'かきおろしいらすと'),
            ('造詣の深かった', 'ぞうけいのふかかった'),
            ('道の角', 'みちのかど'),
            ('米大統領', 'べいだいとうりょう'),
            ('一本松', 'いっぽんまつ'),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.reader.candidates(text)['input'], reading)

    def test_halfwidth_alternatives_survive_override(self):
        result = self.reader.candidates('2020年のABCの劇伴は50%。')
        self.assertEqual(result['input'], '2020ねんのABCのげきばんは50%｡')
        self.assertTrue(result['alternatives'])
        for variant in result['alternatives']:
            self.assertIn('げきばん', variant['input'])

"""PDF heading layout compatibility; source text and spans stay immutable."""
import unittest

from app.business.insurance_sections import build_sections, pack_evidence


class HeadingLayoutTests(unittest.TestCase):
    def part(self,text):
        return {'part_id':'page-1','doc_id':'bound-v1','page':1,'text':text,'start':20}

    def test_spaced_glued_and_split_number_titles_have_the_same_route(self):
        for header in ['6.3 投保年龄','6.3投保年龄','6.3\n投保年龄','6.3\n\n投保年龄','6.3\r\n\r\n投保年龄']:
            with self.subTest(header=header):
                text=header+'\n投保需达到约定年龄且健康出院。\n6.4年龄错误\n错误需按条款处理。'
                sections=build_sections([self.part(text)])
                self.assertEqual([(s['number'],s['title']) for s in sections],[('6.3','投保年龄'),('6.4','年龄错误')])
                result=pack_evidence('投保年龄和出院条件是什么？',[self.part(text)],budget=700)
                self.assertIn('健康出院',''.join(s['text'] for s in result['segments']))
                for s in result['segments']:
                    self.assertEqual(s['text'],text[s['part_start']:s['part_end']])
                    self.assertEqual(s['start'],20+s['part_start'])

    def test_deeper_number_is_not_backtracked_to_a_short_decimal(self):
        text='1.2.3.4等待期\n按本节约定执行。'
        sections=build_sections([self.part(text)])
        self.assertEqual(sections[0]['number'],'1.2.3.4')
        self.assertEqual(sections[0]['title'],'等待期')

    def test_quantities_and_contents_leaders_are_not_clause_titles(self):
        samples=['1.5万元为限。','1.5 元人民币。','1.25%为上限。',
                 '1.2等待期……2','1.2保险责任 2.1责任免除','1.2 等待期....2']
        for text in samples:
            with self.subTest(text=text):
                self.assertFalse(any(s['number'] for s in build_sections([self.part(text)])))

    def test_no_space_definition_is_still_exact_and_ends_at_body_heading(self):
        text='16现金价值：按约定方法计算。\n17周岁指按生日计算的年龄。\n6.3\n\n投保年龄\n应满足约定要求。'
        sections=build_sections([self.part(text)])
        definitions=[s for s in sections if str(s['number']).startswith('definition:')]
        self.assertEqual([s['title'] for s in definitions],['现金价值','周岁'])
        for s in definitions:
            piece=s['pieces'][0]
            self.assertEqual(s['text'],text[piece['start']:piece['end']])
            self.assertNotIn('6.3',s['text'])
        result=pack_evidence('现金价值是什么？',[self.part(text)],budget=700)
        self.assertIn('现金价值',''.join(x['text'] for x in result['segments']))


if __name__=='__main__':unittest.main()

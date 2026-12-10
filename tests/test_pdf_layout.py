"""Read real generated PDF content streams; no model or external server."""
from collections import Counter
from io import BytesIO
import unittest

from pypdf import PdfReader
from app.services.pdf_layout import extract_pdf,extract_page


def pdf(*drawings):
    objects=[b'<< /Type /Catalog /Pages 2 0 R >>',
             ('<< /Type /Pages /Kids ['+' '.join(f'{4+i*2} 0 R' for i in range(len(drawings)))+f'] /Count {len(drawings)} >>').encode(),
             b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
    for i,drawing in enumerate(drawings):
        content=drawing.encode()
        objects.extend([f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {5+i*2} 0 R >>'.encode(),
            f'<< /Length {len(content)} >>\nstream\n'.encode()+content+b'\nendstream'])
    data=b'%PDF-1.4\n';offsets=[0]
    for i,obj in enumerate(objects,1):
        offsets.append(len(data));data+=f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n'
    xref=len(data);data+=f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode()
    data+=b''.join(f'{o:010} 00000 n \n'.encode() for o in offsets[1:])
    data+=f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
    return PdfReader(BytesIO(data))


def text(value,x,y,size=10):
    return f'BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({value}) Tj ET '


class LayoutTests(unittest.TestCase):
    def test_clipped_side_label_is_not_inserted_between_body_lines(self):
        stream='q 40 420 100 100 re W n BT /F1 10 Tf 1 0 0 1 50 490 Tm (waiver) Tj 1 0 0 1 50 475 Tm (fee) Tj ET Q '
        stream+='q 160 420 400 100 re W n BT /F1 10 Tf 1 0 0 1 160 490 Tm (first serious) Tj 1 0 0 1 160 475 Tm (disease condition.) Tj ET Q '
        page=extract_page(pdf(stream).pages[0],1)
        result=page['body']
        self.assertIn('first serious\ndisease condition.',result)
        self.assertLess(result.index('fee'),result.index('first serious'))
        self.assertTrue(page['diagnostics']['plain_character_multiset_equal'])

    def test_highlight_rectangles_do_not_split_or_reorder_sentence(self):
        stream='q 160 420 400 100 re W n '
        stream+='q 160 480 40 12 re f Q BT /F1 10 Tf 1 0 0 1 160 490 Tm (NOT) Tj 1 0 0 1 180 490 Tm (pay 100.) Tj ET Q '
        page=extract_page(pdf(stream).pages[0],1)
        self.assertIn('NOTpay100.',''.join(page['body'].split()))
        self.assertEqual(Counter(''.join(page['body'].split())),Counter('NOTpay100.'))

    def test_footnotes_are_preserved_separately_after_all_page_bodies(self):
        first=text('Body first page.',160,600)+text('continued',160,190)
        first+='40 160 m 185 160 l S '+text('1 footnote definition retained.',40,140,8)
        second=text('body second page.',160,750)
        result=extract_pdf(pdf(first,second))
        self.assertIn('continued',result['pages'][0]['body'])
        self.assertNotIn('definition',result['pages'][0]['body'])
        self.assertIn('definition',result['pages'][0]['footnotes'])
        self.assertLess(result['markdown'].index('body second'),result['markdown'].index('footnote definition'))

    def test_small_inline_number_stays_at_its_x_position(self):
        stream='BT /F1 10 Tf 1 0 0 1 160 600 Tm (diagnosis) Tj 1 0 0 1 200 604 Tm /F1 5 Tf (3) Tj 1 0 0 1 205 600 Tm /F1 10 Tf (date.) Tj ET'
        result=extract_page(pdf(stream).pages[0],1)
        self.assertEqual(''.join(result['body'].split()),'diagnosis3date.')

    def test_map_restores_each_non_whitespace_character_from_source_fragment(self):
        result=extract_page(pdf(text('No payment 100.',160,600)).pages[0],1)
        by_id={s['id']:s for s in result['spans']}
        for block in result['blocks']:
            for item in block['mapping']:
                source=by_id[item['span_id']]['text'].strip('\r\n')
                self.assertEqual(block['text'][item['start']:item['end']],source[item['source_fragment_start']:item['source_fragment_end']])

    def test_rotated_text_uses_visible_fallback_not_geometric_guess(self):
        drawing='BT /F1 10 Tf 0 1 -1 0 100 100 Tm (Rotated NOT 100.) Tj ET'
        result=extract_page(pdf(drawing).pages[0],1)
        self.assertEqual(result['diagnostics']['fallback'],'unreliable_or_rotated_position')
        self.assertIn('NOT 100',result['body'])


if __name__=='__main__':unittest.main()

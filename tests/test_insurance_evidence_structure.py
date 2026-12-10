"""Legal evidence boundaries, literal provenance and process isolation."""
import hashlib
import unittest

from app.business.insurance_sections import build_evidence_structure, pack_structured_evidence


class EvidenceStructureTests(unittest.TestCase):
    def part(self, text, number=1, **kwargs):
        return {"part_id": "part-" + str(number), "doc_id": "doc-v1", "page": number,
                "region": "body", "text": text, **kwargs}

    def assert_provenance(self, references, parts):
        raw = {p["part_id"]: p for p in parts}
        for ref in references:
            self.assertEqual(hashlib.sha256(ref["text"].encode()).hexdigest(), ref["structure"]["contentSha256"])
            covered = set()
            for span in ref["spans"]:
                actual = raw[span["part_id"]]["text"][span["part_start"]:span["part_end"]]
                self.assertEqual(actual, ref["text"][span["outputStart"]:span["outputEnd"]])
                covered.update(range(span["outputStart"], span["outputEnd"]))
            self.assertTrue(all(c.isspace() for i, c in enumerate(ref["text"]) if i not in covered))

    def test_cross_page_prerequisite_is_not_a_separately_selectable_tail(self):
        parts = [self.part("1.4 保险责任\n\n被保险人发生约定事故后在约定医院治疗，且已从医保取得补偿的，我们对合", 1),
                 self.part("理必要费用超过起付额的部分按约定比例给付。\n被保险人未取得医保补偿的，另按约定比例给付。", 2)]
        refs = build_evidence_structure(parts)["references"]
        first = next(r for r in refs if "合理必要" in r["text"].replace("\n", ""))
        self.assertIn("在约定医院治疗", first["text"])
        self.assertEqual([s["page"] for s in first["spans"]], [1, 2])
        self.assertFalse(any(r["text"].startswith("理必要费用") for r in refs))
        self.assertTrue(any(r["text"].startswith("被保险人未取得") for r in refs))
        self.assert_provenance(refs, parts)

    def test_multiple_sql_parents_on_the_same_page_form_one_sentence(self):
        parts = [self.part("1.2 等待期\n\n若被保险人于约定期间确诊", 1),
                 self.part("则不承担该项责任，但意外伤害所致不受限制。", 2, page=1)]
        refs = build_evidence_structure(parts)["references"]
        self.assertEqual(len(refs), 1)
        self.assertIn("确诊\n则", refs[0]["text"])
        self.assertEqual(len(refs[0]["spans"]), 2)
        self.assert_provenance(refs, parts)

    def test_page_gap_and_footnote_cannot_complete_a_body_tail(self):
        parts = [self.part("1.2 保险责任\n\n在约定医院治疗并满足", 1),
                 self.part("全部前提才给付。", 3),
                 self.part("1约定医院指医院名单。", 4, region="footnote")]
        refs = build_evidence_structure(parts)["references"]
        body = [r for r in refs if r["role"] != "definition"]
        self.assertFalse(body)
        self.assertTrue(any(r["role"] == "definition" for r in refs))
        self.assert_provenance(refs, parts)

    def test_material_parent_keeps_nested_items_and_shared_notice_scope(self):
        text = ("4.3 保险金申请\n\n申请时应提供下列资料：\n\n"
                "4.3.1 特定医疗保险金申请所需的证明和资料\n\n"
                "1.保险合同；\n2.申请人有效身份证件；\n"
                "3.经指定医疗机构出具的医疗证明及原始凭证，包括：\n"
                "（1）账单与发票；\n（2）被保险人姓名；\n（3）医生名称；\n（4）病历；\n（5）处方。\n"
                "4.所能提供的其他证明和资料。\n\n"
                "4.3.2 其他保险金申请所需的证明和资料\n\n按照约定流程申请。\n\n"
                "以上证明和资料不完整的，我们将一次性通知申请人补充。\n\n"
                "附录3：\n\n特定医疗审核评估及就医安排流程\n\n"
                "一、特定医疗就医资格评估\n\n应提供下列材料：\n\n"
                "1．保险合同；\n2．身份证件；\n3．医疗证明。\n\n"
                "以上证明和资料不完整的，我们将通知被保险人补充。")
        parts = [self.part(text)]
        refs = build_evidence_structure(parts)["references"]
        group = next(r for r in refs if r["role"] == "material_list" and r["workflow"]["kind"] == "claim_application")
        self.assertEqual(len(group["structure"]["items"]), 4)
        item = group["structure"]["items"][2]
        self.assertIn("（5）处方", group["text"][item["start"]:item["end"]])
        notices = [r for r in refs if r["role"] == "supplement_notice"]
        self.assertEqual({r["workflow"]["kind"] for r in notices}, {"claim_application", "treatment_qualification"})
        claim_notice = next(r for r in notices if r["workflow"]["kind"] == "claim_application")
        self.assertEqual(claim_notice["structure"]["clausePath"][-1]["number"], "4.3")
        self.assertNotEqual(notices[0]["workflow"]["id"], notices[1]["workflow"]["id"])
        result = pack_structured_evidence(parts, "特定医疗保险金申请还需哪些材料，不全怎么办？", budget=1200)
        self.assertIn(claim_notice, result["references"])
        self.assert_provenance(refs, parts)

    def test_table_label_and_self_contained_receipt_are_preserved(self):
        text = ("4.3 保险金申请\n\n申请需提供下列证明和资料：\n\n"
                "意 外 医 疗 和 救 护 车 津 贴\n申 请 所 需 的 证 明 和 资 料\n\n"
                "1.保险合同；\n2.申请人有效身份证件；\n"
                "3.医院出具的医疗证明。\n4.申请救护车津贴保险金，需提供救护车费用收据；\n"
                "5.所能提供的其他证明和资料。\n\n"
                "以上证明和资料不完整的，我们将一次性通知申请人补充。")
        parts = [self.part(text)]
        refs = build_evidence_structure(parts)["references"]
        group = next(r for r in refs if r["role"] == "material_list")
        self.assertIn("救护车津贴", group["structure"]["listTitle"])
        receipt = next(r for r in refs if r["role"] == "material_item")
        self.assertEqual(receipt["structure"]["itemKind"], "special_receipt")
        self.assertEqual(receipt["listParent"], group["listParent"])
        self.assertNotIn("保险合同", receipt["text"])
        self.assert_provenance(refs, parts)

    def test_namespace_version_and_source_mixtures_are_rejected(self):
        for key in ("doc_id", "tenant_id", "versionNo", "source_id"):
            with self.subTest(key=key):
                one, two = self.part("1.2 保险责任\n\n规则。", 1), self.part("规则。", 2)
                one[key], two[key] = "one", "two"
                with self.assertRaises(ValueError):
                    build_evidence_structure([one, two])
        with self.assertRaises(ValueError):
            build_evidence_structure([self.part("规则。", 1, tenant_id="one"), self.part("规则。", 2)])

    def test_budget_never_turns_complete_rule_into_partial_sentence(self):
        text = "1.2 保险责任\n\n被保险人满足" + "约定条件" * 90 + "才承担约定责任。"
        result = pack_structured_evidence([self.part(text)], "保险责任有哪些条件？", budget=256)
        self.assertFalse(result["references"])

    def test_markdown_hard_breaks_keep_the_same_materials_and_workflows(self):
        text = ("4.3 保险金申请\n\n申请时应提供下列资料：\n\n"
                "4.3.1 特 定 医 疗\n保 险 金 申 请\n所需的证明和资料\n\n"
                "1.保险合同；\n2.有效身份证件；\n3.医院医疗证明，包括：\n"
                "（1）病历；\n（2）处方。\n4.所能提供的其他证明和资料。\n\n"
                "以上证明和资料不完整的，我们将一次性通知申请人补充。\n\n"
                "附录3：\n\n特定医疗审核评估及就医安排流程\n\n"
                "一、特定医疗就医资格评估\n\n应提供下列材料：\n\n"
                "1．保险合同；\n2．身份证件；\n3．医院证明。\n\n"
                "以上证明和资料不完整的，我们将通知被保险人补充。")
        raw = build_evidence_structure([self.part(text)])["references"]
        folded_parts = [self.part(text.replace("\n\n", "  \n"))]
        folded = build_evidence_structure(folded_parts)["references"]
        def semantic(refs):
            return [(r["role"], r["workflow"]["kind"], r["workflow"]["title"],
                     [(x["number"], x["title"]) for x in r["clausePath"]],
                     "".join(r["text"].split()), [i["kind"] for i in r["structure"]["items"]])
                    for r in refs]
        self.assertEqual(semantic(raw), semantic(folded))
        self.assert_provenance(folded, folded_parts)

    def test_separately_requested_notification_has_coverage_under_source_limit(self):
        text = ("4.2 保险事故通知\n\n知道保险事故发生后应在约定期限内通知我们。\n\n"
                "4.3 保险金申请\n\n申请需提供下列证明和资料：\n\n"
                "医疗保险金和救护车津贴申请所需的证明和资料\n\n"
                "1.保险合同；\n2.申请人有效身份证件；\n3.医院出具的医疗证明。\n"
                "4.申请救护车津贴保险金，需提供救护车费用收据；\n"
                "5.所能提供的其他证明和资料。\n\n"
                "以上证明和资料不完整的，我们将一次性通知申请人补充。\n\n"
                "4.4 保险金给付\n\n医院医疗证明和救护车收据是审核有关资料。")
        result = pack_structured_evidence([self.part(text)],
                    "申请救护车津贴，事故后多久通知？除一般医疗资料外需要什么收据，缺项怎么补？",
                    budget=1200, max_sources=5)
        kinds = {r["workflow"]["kind"] for r in result["references"]}
        self.assertIn("notice", kinds)
        self.assertTrue(any(r["role"] == "supplement_notice" for r in result["references"]))
        self.assertTrue(any(r["role"] == "material_item" for r in result["references"]))

    def test_semicolon_condition_paragraphs_cannot_drop_the_consequence(self):
        prefix = "1.2 保险责任\n\n须同时满足以下条件：\n（1）在约定机构治疗；\n\n（2）费用属于约定范围；"
        complete = prefix + "\n\n满足以上条件的，我们按合同约定给付；否则不承担该项责任。"
        refs = build_evidence_structure([self.part(complete)])["references"]
        self.assertEqual(len(refs), 1)
        self.assertIn("约定机构", refs[0]["text"])
        self.assertIn("否则不承担", refs[0]["text"])
        self.assertFalse(build_evidence_structure([self.part(prefix)])["references"])

    def test_english_pdf_sentence_closes_but_numeric_heading_does_not(self):
        parts = [self.part("A waiting period is 30 days.")]
        refs = pack_structured_evidence(parts, "What is the waiting period?", budget=3000, max_sources=5)["references"]
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["text"], parts[0]["text"])
        self.assertFalse(build_evidence_structure([self.part("1.25")])["references"])
        self.assertFalse(build_evidence_structure([self.part("1.2.")])["references"])
        self.assertFalse(build_evidence_structure([self.part("An unfinished condition;")])["references"])
        combined = build_evidence_structure([self.part("A waiting period is 30 days. Verify the event date. No automatic payout is allowed.")])["references"]
        self.assertEqual([r["text"] for r in combined], ["A waiting period is 30 days.", "Verify the event date.", "No automatic payout is allowed."])

    def test_notice_deadline_and_exceptions_share_coverage_without_catalogue(self):
        text = ("5.2 保险事故通知\n\n险种简称：团体医疗\n险种代码：XXXX\n保险条款。\n\n"
                "1.1 保险责任\n\n团体医疗的医疗保险费用按约定比例给付。\n\n"
                "5.2 保险事故通知\n\n应在约定期间内通知我们。\n\n"
                "如果因重大过失未及时通知，导致原因与损失无法确定，只对无法确定部分不承担责任，但不影响确定的除外。")
        refs = pack_structured_evidence([self.part(text)],
                "团体医疗要求多久报案？如果没及时报案是否全部不赔，有哪些限制和例外？",
                max_sources=5, budget=3000)["references"]
        self.assertTrue(any("应在约定期间" in r["text"] for r in refs))
        self.assertTrue(any("无法确定部分" in r["text"] for r in refs))
        self.assertFalse(any("险种简称" in r["text"] for r in refs))

    def test_compound_question_reserves_a_short_last_subquestion_answer(self):
        text = ("1.1 保险责任\n\n被保险人确诊约定疾病后，按约定免予收取保险合同的剩余保费。\n\n"
                "已获豁免合同的权益与正常交费合同相同。\n\n"
                "8.1 合同构成\n\n保险合同由保险单与有关保费材料构成。\n\n"
                "8.2 其他约定\n\n保险合同的保险费交费期间在保险单载明。")
        refs = pack_structured_evidence([self.part(text)],
                "确诊疾病后哪些保险合同剩余保险费可以豁免？已获豁免合同的权益如何处理？",
                max_sources=2, budget=3000)["references"]
        self.assertTrue(any("权益与正常交费" in r["text"] for r in refs))
        self.assertTrue(any("剩余保费" in r["text"] for r in refs))

    def test_comparison_keeps_parallel_conditional_branches_as_one_budget_group(self):
        text = ("1.4 保险责任\n\n在保险期间内，按以下约定承担责任：\n\n"
                "被保险人已有其他补偿的，按约定方案处理费用。\n"
                "被保险人未有其他补偿的，按另一方案处理费用。\n"
                "保险期间内累计给付不超过约定限额。\n\n"
                "4.3 保险金申请\n\n申请须提交约定的费用材料与补偿证明。")
        built = build_evidence_structure([self.part(text)])["references"]
        branches = [r for r in built if r["structure"].get("parallelGroup")]
        self.assertEqual(len(branches), 2)
        self.assertEqual(branches[0]["structure"]["parallelGroup"], branches[1]["structure"]["parallelGroup"])
        self.assertTrue(all("累计给付" not in r["text"] for r in branches))
        for slots in (2,5):
            packed = pack_structured_evidence([self.part(text)], "已有补偿和没有补偿分别怎么处理费用？还有什么限额？",
                                             budget=3000, max_sources=slots)
            self.assertTrue(all(any(r["id"] == b["id"] for r in packed["references"]) for b in branches))
            self.assertEqual(len(packed["trace"]["parallel_groups_selected"]), 1)

    def test_comparison_never_fits_only_half_a_parallel_budget_group(self):
        one = "被保险人已有保障身份的，" + "按约定条件核对有关材料" * 12 + "，按方案处理。"
        two = "被保险人未有保障身份的，" + "按另一约定条件核对材料" * 12 + "，按另一方案处理。"
        text = "1.4 保险责任\n\n" + one + "\n" + two
        parts = [self.part(text)]
        for budget, slots in [(256,5),(3000,1)]:
            refs = pack_structured_evidence(parts, "已有和未有保障身份分别如何处理？", budget=budget, max_sources=slots)["references"]
            self.assertFalse(any(r["structure"].get("parallelGroup") for r in refs))


if __name__ == "__main__":
    unittest.main()

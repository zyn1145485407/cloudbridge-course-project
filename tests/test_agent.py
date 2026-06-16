import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloudbridge.data import fix_mojibake, normalize_question, read_competition_questions, split_user_questions
from cloudbridge.rag import KnowledgeBase
from cloudbridge.agent import CustomerServiceAgent


class AgentTests(unittest.TestCase):
    def test_fix_mojibake_restores_chinese_question(self):
        broken = "璇烽棶浣犱滑瀹剁殑鍟嗗搧鏀寔7澶╂棤鐞嗙敱閫€鎹㈣揣鍚楋紵"

        self.assertTrue(fix_mojibake(broken).startswith("请问你们家的商品支持7天无理由退换货吗"))


    def test_read_competition_questions_handles_embedded_newlines(self):
        csv_path = ROOT / "tests" / "questions_tmp.csv"
        csv_path.write_text('id,question\n1,"第一问？\n第二问？"\n', encoding="utf-8")

        try:
            rows = read_competition_questions(csv_path)
        finally:
            csv_path.unlink(missing_ok=True)

        self.assertEqual(rows, [{"id": "1", "question": "第一问？\n第二问？"}])

    def test_normalize_question_keeps_english_words_in_one_question(self):
        question = "How can you set quick release for a multi-use pressure cooker and air fryer?"

        normalized = normalize_question(question)
        parts = split_user_questions(question)

        self.assertIn("quick release", normalized)
        self.assertEqual(len(parts), 1)
        self.assertIn("quick release", parts[0])

    def test_fix_mojibake_keeps_valid_chinese_text(self):
        question = "如何为洗碗机添加洗涤剂？"

        self.assertEqual(fix_mojibake(question), question)


    def test_knowledge_base_retrieves_relevant_manual_passage(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "电钻手册.txt").write_text(
            "DCB107、DCB112 电池组充电中 <PIC:drill0_04> 电池组已充满 <PIC:drill0_05> 过热/过冷延迟 <PIC:drill0_06>",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("DCB107 指示灯闪烁代表什么含义", top_k=1)

        self.assertEqual(results[0].manual, "电钻手册")
        self.assertIn("电池组充电中", results[0].text)

    def test_knowledge_base_parses_competition_manual_payload(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "空调手册.txt").write_text(
            '["# 空调\\n# 清洁空气滤网\\n关闭空调并切断电源。取下空气滤网，用清水清洁后晾干。<PIC>", ["Manual10_01"]]',
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("如何清洁空调的空气滤网？", top_k=1, manual_hint="空调手册")

        self.assertIn("关闭空调并切断电源", results[0].text)
        self.assertIn("<PIC:Manual10_01>", results[0].text)
        self.assertNotIn('["', results[0].text)

    def test_knowledge_base_parses_concatenated_manual_payloads(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "汇总英文手册.txt").write_text(
            '["# Coffee machine\\n# ENERGY SAVING MODE\\nPress Espresso and Lungo together.<PIC>", ["Manual07_1"]]\n'
            '["# Microwave oven\\n# ENERGY SAVING MODE\\nPress the kitchen timer pad.<PIC>", ["Manual29_1"]]',
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("How to use energy saving mode of a coffee machine?", top_k=1, manual_hint="汇总英文手册")

        self.assertIn("Coffee machine", results[0].text)
        self.assertIn("<PIC:Manual07_1>", results[0].text)
        self.assertNotIn("Microwave oven", results[0].text)


    def test_agent_splits_and_answers_multiple_service_questions(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "政策手册.txt").write_text(
            "商品支持7天无理由退换货。非质量问题退换货，寄回运费由用户承担。质量问题由商家承担运费。",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        answer = agent.answer("请问商品支持7天无理由退换货吗？需要自己承担运费吗？").text

        self.assertIn("7天无理由", answer)
        self.assertIn("运费", answer)
        self.assertEqual(answer.count("您好"), 1)
        self.assertNotIn("1.", answer)


    def test_submission_writer_outputs_required_columns(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "政策手册.txt").write_text("商品支持7天无理由退换货。", encoding="utf-8")
        question_csv = ROOT / "tests" / "question_public_tmp.csv"
        question_csv.write_text('id,question\n1,商品支持7天无理由退换货吗？\n', encoding="utf-8")
        out_csv = ROOT / "tests" / "submission_tmp.csv"

        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)
        agent.write_submission(question_csv, out_csv)

        with out_csv.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0].keys()), ["id", "ret"])
        self.assertEqual(rows[0]["id"], "1")
        self.assertIn("7天无理由", rows[0]["ret"])
        question_csv.unlink(missing_ok=True)
        out_csv.unlink(missing_ok=True)

    def test_agent_prefers_service_policy_for_common_after_sales_question(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "键盘手册.txt").write_text("购买后60天内请将产品退回经销商。", encoding="utf-8")
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        answer = agent.answer("请问你们家的商品支持7天无理由退换货吗？需要自己承担运费吗？").text

        self.assertIn("支持7天无理由", answer)
        self.assertIn("质量问题", answer)
        self.assertNotIn("键盘手册", answer)

    def test_agent_uses_session_context_for_follow_up_question(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "政策手册.txt").write_text("退款会原路返回。", encoding="utf-8")
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        agent.answer("退款多久能到账？", session_id="s1")
        follow_up = agent.answer("再详细点", session_id="s1").text

        self.assertIn("退款", follow_up)
        self.assertIn("原支付路径", follow_up)

    def test_agent_returns_picture_markers_for_drill_charger_question(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "电钻手册.txt").write_text("DCB107 DCB112 充电器说明。", encoding="utf-8")
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        answer = agent.answer("我的DCB107或DCB112型号电钻指示灯闪烁时，这些闪烁标识代表什么含义？")

        self.assertIn("电池组充电中", answer.text)
        self.assertIn("<PIC:drill0_04>", answer.text)
        self.assertIn("drill0_04", answer.pictures)

    def test_reference_sample_templates_are_prioritized(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "政策手册.txt").write_text("占位内容", encoding="utf-8")
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        township = agent.answer("请问你们的商品能送到乡镇吗？需要额外加运费吗？多久能到？").text
        pickup = agent.answer("物流一直显示待揽收，是什么原因？").text
        repair = agent.answer("我购买的商品，售后维修后，使用不到10天又出现同样的故障，而且维修人员说这次故障是上次维修不彻底导致的，请问该怎么处理？").text

        self.assertIn("支持送到大部分乡镇", township)
        self.assertIn("一般不需要额外加运费", township)
        self.assertIn("大概率是商品已打包完成", pickup)
        self.assertIn("支持免费重新维修", repair)
        self.assertIn("延长维修质保期", repair)

    def test_manual_hint_limits_retrieval_to_expected_manual(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "空调手册.txt").write_text("空调清洁滤网时，请先关闭空调并切断电源，然后取下滤网用清水冲洗并晾干。", encoding="utf-8")
        (manual_dir / "功能键盘手册.txt").write_text("功能键盘可以通过组合键清洁键帽，并支持多媒体按键。", encoding="utf-8")
        kb = KnowledgeBase.from_manual_directory(manual_dir)
        agent = CustomerServiceAgent(kb)

        answer = agent.answer("怎么清洁滤网？", manual_hint="空调手册")

        self.assertIn("空调手册", answer.text)
        self.assertNotIn("功能键盘手册", answer.text)

    def test_retrieval_prefers_action_heading_over_generic_step_mentions(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "发电机手册.txt").write_text(
            "# 过载指示灯\n过载指示灯亮起时，请按以下步骤操作：1. 关闭设备。2. 降低负载。\n"
            "# 启动发动机\n1. 打开油箱通气口。2. 将燃油开关旋钮置于开启位置。3. 将发动机开关置于开启位置。",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("启动发电机发动机的前两个步骤是什么？", top_k=1, manual_hint="发电机手册")

        self.assertIn("启动发动机", results[0].text)

    def test_retrieval_expands_component_question(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "空调手册.txt").write_text(
            "# 操作须知\n切勿堵塞进风口或出风口。\n"
            "# 室内机\n前盖板、空气滤网、进风口、出风口、信号接收器。\n"
            "# 室外机\n进风口、出风口、连接线和排水管。",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("空调的重要组成部件有哪些？", top_k=1, manual_hint="空调手册")

        self.assertIn("室内机", results[0].text)

    def test_retrieval_prefers_overview_for_parts_question(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "洗碗机手册.txt").write_text(
            "# 亮碟剂\n亮碟剂用于提高烘干效果。\n"
            "\n\n# 概览\n1. 台式 2. 上层喷淋臂 3. 下层碗篮 4. 下层喷淋臂 5. 过滤器 6. 控制面板 7. 机门 8. 洗涤剂盒 <PIC:Dish_washer_08>",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("洗碗机的部件有哪些？", top_k=1, manual_hint="洗碗机手册")

        self.assertIn("上层喷淋臂", results[0].text)

    def test_retrieval_prefers_add_detergent_over_troubleshooting(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "洗碗机手册.txt").write_text(
            "# 洗涤剂盒内残留洗涤剂\n添加洗涤剂时洗涤剂盒潮湿，请保持干燥。\n"
            "\n\n# 添加洗涤剂\n1. 向右推动卡扣打开洗涤剂盒盖。<PIC:Dish_washer_03> 2. 加入建议量的粉末或块状洗涤剂。<PIC:Manual06_4> 3. 轻轻按下关闭盒盖。",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("如何为洗碗机添加洗涤剂？", top_k=1, manual_hint="洗碗机手册")

        self.assertIn("添加洗涤剂", results[0].text)
        self.assertIn("Dish_washer_03", results[0].pictures)

    def test_retrieval_keeps_late_subsections_in_long_passage(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        filler = "填充内容。" * 220
        (manual_dir / "洗碗机手册.txt").write_text(
            f"# 喷淋臂清洁\n为保证机器高效运行，至少每周清洁一次喷淋臂。{filler}"
            "# 下层喷淋臂\n向上拉动下层喷淋臂拆下。"
            "# 上层喷淋臂\n检查上层喷淋臂上的孔是否堵塞。向左旋转螺母拆下上层喷淋臂。<PIC:Manual06_23>",
            encoding="utf-8",
        )
        kb = KnowledgeBase.from_manual_directory(manual_dir)

        results = kb.search("如何清洁洗碗机的上层喷淋臂？", top_k=1, manual_hint="洗碗机手册")

        self.assertIn("上层喷淋臂", results[0].text)

    def test_pressure_cooker_component_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "占位手册.txt").write_text("占位内容", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        first_use = agent.answer(
            "If this is the first time to use airfryer, What should I do before first use?"
        ).text
        lid = agent.answer(
            "How can you set pressure cooking lid for a multi-use pressure cooker and air fryer?"
        ).text
        shield_info = agent.answer(
            "What do you know about anti-block shield for a multi-use pressure cooker and air fryer?"
        ).text
        shield_install = agent.answer(
            "How can you set anti-block shield for a multi-use pressure cooker and air fryer?"
        ).text
        ring = agent.answer(
            "What do you know about sealing ring of a multi-use pressure cooker and air fryer?"
        ).text
        natural_release = agent.answer(
            "What can you know about natural release(NRorNPR) of a multi-use pressure cooker and air fryer?"
        ).text

        self.assertIn("remove the packaging material", first_use.lower())
        self.assertIn("Closing the lid", lid)
        self.assertIn("Manual30_13", lid)
        self.assertIn("necessary for pressure cooking", shield_info)
        self.assertIn("Manual30_19", shield_info)
        self.assertIn("snaps into position", shield_install)
        self.assertIn("Manual30_35", shield_install)
        self.assertIn("air-tight seal", ring)
        self.assertIn("Manual30_16", ring)
        self.assertIn("depressurizes naturally", natural_release)
        self.assertIn("Manual30_9", natural_release)

    def test_vacuum_maintenance_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        anatomy = agent.answer("What is the robot anatomy of the vacuum?").text
        empty_bin = agent.answer(
            "What is the proper procedure for emptying the vacuum cleaner's bin?"
        ).text
        clean_filter = agent.answer(
            "What is the correct procedure for cleaning the vacuum cleaner filter?"
        ).text
        full_bin_sensors = agent.answer(
            "What is the proper procedure for cleaning the full bin sensors on a vacuum cleaner?"
        ).text
        contacts = agent.answer(
            "What is the proper procedure for cleaning the sensors and charging contacts on a vacuum cleaner?"
        ).text
        home_base = agent.answer(
            "What is the correct procedure for positioning the home base of a vacuum cleaner?"
        ).text
        caster = agent.answer(
            "What is the proper procedure for cleaning the front caster wheel of a vacuum cleaner?"
        ).text
        side_brush = agent.answer(
            "What is the correct procedure for cleaning the side brush of a vacuum cleaner?"
        ).text

        self.assertIn("localization camera", anatomy.lower())
        self.assertIn("debris extractors", anatomy.lower())
        self.assertIn("Manual32_3", anatomy)
        self.assertIn("bin release button", empty_bin)
        self.assertIn("Manual32_8", empty_bin)
        self.assertIn("yellow tab", clean_filter)
        self.assertIn("Manual32_11", clean_filter)
        self.assertIn("inner and outer sensor ports", full_bin_sensors)
        self.assertIn("Manual32_14", full_bin_sensors)
        self.assertIn("Do not spray cleaning solution", contacts)
        self.assertIn("Manual32_18", contacts)
        self.assertIn("1.5 feet", home_base)
        self.assertIn("4 feet away from stairs", home_base)
        self.assertIn("pull firmly", caster.lower())
        self.assertIn("Manual32_15", caster)
        self.assertIn("coin or small screwdriver", side_brush)
        self.assertIn("Manual32_16", side_brush)

    def test_snowmobile_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        starting = agent.answer(
            "What are the detailed steps to start the engine of a snowmobile?"
        ).text
        belt_holder = agent.answer("What is a V-BeltHolder?").text
        throttle = agent.answer(
            "What are the steps to adjust the throttle cable on a snowmobile?"
        ).text
        steering = agent.answer(
            "What is the proper way to use the steering system on a snowmobile?"
        ).text
        uphill = agent.answer(
            "What are the proper techniques for riding uphill on a snowmobile?"
        ).text
        downhill = agent.answer(
            "What are the proper techniques for riding downhill on a snowmobile?"
        ).text
        side_hill = agent.answer(
            "What are the correct techniques for crossing a slope on a snowmobile?"
        ).text
        cleaning = agent.answer("What are the steps to clean a snowmobile?").text

        self.assertIn("parking brake", starting)
        self.assertIn("starter lever", starting)
        self.assertIn("Manual34_116", starting)
        self.assertIn("spare V-belt", belt_holder)
        self.assertIn("Manual34_51", belt_holder)
        self.assertIn("adjuster locknut", throttle)
        self.assertIn("Manual34_148", throttle)
        self.assertIn("excessive free play", steering)
        self.assertIn("Manual34_109", steering)
        self.assertIn("reduce the throttle", uphill)
        self.assertIn("uphill side", uphill)
        self.assertIn("engine compression", downhill)
        self.assertIn("Manual34_128", downhill)
        self.assertIn("uphill leg", side_hill)
        self.assertIn("Manual34_129", side_hill)
        self.assertIn("mild soap", cleaning)
        self.assertIn("rinse and dry completely", cleaning)

    def test_camera_and_television_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        camera_power = agent.answer("What are the steps to power the camera?").text
        manual_program = agent.answer(
            "What are the best methods for memorizing communication channels using a manual program?"
        ).text
        dvd = agent.answer(
            "What are the steps to properly connect a DVD player to a television or audio system for optimal performance?"
        ).text
        troubleshooting = agent.answer(
            "What are the key factors to check when troubleshooting technical issues or malfunctions?"
        ).text

        self.assertIn("802.3af PoE", camera_power)
        self.assertIn("300 ft", camera_power)
        self.assertIn("MEMORY/ERASE", manual_program)
        self.assertIn("Manual35_9", manual_program)
        self.assertIn("component-video", dvd.lower())
        self.assertIn("Manual35_43", dvd)
        self.assertIn("power cord", troubleshooting)
        self.assertIn("local interference", troubleshooting)
        self.assertIn("Manual35_45", troubleshooting)

    def test_lawn_mower_service_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        loading = agent.answer("How can you load a lawn mower?").text
        unloading = agent.answer("How can you unload a lawn mower?").text
        oil = agent.answer("How can you change the engine oil of a lawn mower?").text
        filters = agent.answer("How can you remove the filters of a lawn mower?").text
        belt = agent.answer("How can you replace the mower belt of a lawn mower?").text

        self.assertIn("Back the machine up the ramp", loading)
        self.assertIn("Manual23_64", loading)
        self.assertIn("Drive the machine forward down the ramp", unloading)
        self.assertIn("15 degrees", unloading)
        self.assertIn("run for 5 minutes", oil)
        self.assertIn("Manual23_75", oil)
        self.assertIn("primary filter", filters)
        self.assertIn("Manual23_72", filters)
        self.assertIn("3/8-inch ratchet", belt)
        self.assertIn("Manual23_100", belt)

    def test_microwave_feature_questions_use_specific_manual_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        controls = agent.answer("How can you set up control of a over-the-range microwave?").text
        light_timer = agent.answer("How can you set the light timer of a over-the-range microwave?").text
        favorite = agent.answer("How can you set yout favorite recipe with a over-the-range microwave?").text
        reheat = agent.answer("How can you reheat food with a over-the-range microwave?").text
        defrost = agent.answer("How can you use auto defrost of a over-the-range microwave?").text
        oven_light = agent.answer("How can you replace the oven light of a over-the-range microwave?").text

        self.assertIn("beep sound", controls)
        self.assertIn("Manual24_10", controls)
        self.assertIn("Lo Light", light_timer)
        self.assertIn("Manual24_11", light_timer)
        self.assertIn("one cooking instruction", favorite)
        self.assertIn("Manual24_17", favorite)
        self.assertIn("Casserole", reheat)
        self.assertIn("Manual24_30", reheat)
        self.assertIn("three defrost sequences", defrost)
        self.assertIn("Manual24_33", defrost)
        self.assertIn("30 or 40 watt", oven_light)
        self.assertIn("Manual24_56", oven_light)

    def test_lawn_mower_roll_bar_and_motherboard_connectors_are_specific(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        roll_bar = agent.answer("How can you lower the roll bar of a lawn mower?").text
        jumpers = agent.answer("How can you set the jumpers of a motherboard?").text
        rear_panel = agent.answer("How can you set the rear panel connectors of a motherboard?").text
        tpm = agent.answer(
            "How do you know about TPM connector (14-1 pin TPM) for a motherboard?"
        ).text

        self.assertIn("hairpin cotters", roll_bar)
        self.assertIn("Manual23_32", roll_bar)
        self.assertIn("short the two pins", jumpers)
        self.assertIn("Manual25_34", jumpers)
        self.assertIn("PS/2", rear_panel)
        self.assertIn("Manual25_35", rear_panel)
        self.assertIn("digital certificates", tpm)
        self.assertIn("Manual25_40", tpm)

    def test_mid_dataset_product_questions_do_not_reuse_wrong_sections(self):
        manual_dir = ROOT / "tests" / "manuals_tmp"
        manual_dir.mkdir(exist_ok=True)
        (manual_dir / "placeholder.txt").write_text("placeholder content", encoding="utf-8")
        agent = CustomerServiceAgent(KnowledgeBase.from_manual_directory(manual_dir))

        cases = [
            ("在滑航速度下驾驶摩托艇转弯时，有哪些技巧能在急转弯时保证稳定性和操控性？", "车把转回较小角度", "Manual40_26"),
            ("驾驶摩托艇时，有哪些技巧能在完成大椭圆转弯、绕圈和8字行驶动作的同时，保持操控性和稳定性？", "逐渐缩小圈径", "Manual40_24"),
            ("在驾驶摩托艇进行中低速转弯时，如何控制油门并保持行驶的稳定性和操控性？", "转向时必须始终加油门", "Manual40_20"),
            ("如何驾驶摩托艇以拖曳速度直行和转弯，保证操作的平顺性和操控性？", "15–21米", "Manual40_19"),
            ("摩托艇全加速行驶时，如何安全平稳地将其停稳？", "松开油门手柄直至停止", "Manual40_25"),
            ("清洗油箱滤网的详细步骤是什么？", "用溶剂清洗滤网", "Manual31_32"),
            ("水泵安全排放燃油的正确步骤是什么？", "化油器浮子室", "Manual31_41"),
            ("如何为温控器设置日期和时间，以实现精准的日程和温度控制？", "调整年份", "Manual36_26"),
            ("如何在不影响已编程日程的情况下，临时更改温控器的温度设置？", "下一个预定时间段", "Manual36_32"),
            ("设备或系统中构成处理器单元的关键组件或部件有哪些？", "HDMI电视端口", "Manual38_2"),
            ("如何拆卸和重新安装功能键盘的轴体？", "拔轴器", "Manual21_15"),
            ("如何在硬件模式下使用功能键盘？", "FN键+F1", "硬件模式"),
            ("如何为蓝牙激光鼠标安装电池？", "正负极", "电池"),
            ("如何为蓝牙激光鼠标卸载WIDCOMM蓝牙驱动程序？", "添加或删除程序", "WIDCOMM"),
            ("如何首次为蓝牙激光鼠标使用该驱动程序？", "初始配置向导", "Manual27_17"),
            ("如何清洁烤箱外部？", "腐蚀性或研磨性", "湿布"),
            ("如何使用烤箱的烤架？", "凸面朝上或朝下", "oven_10"),
            ("如何使用烤箱的烤架烤盘套装？", "搪瓷容器", "oven_13"),
            ("如何使用烤箱的油脂过滤器？", "风扇对面", "oven_14"),
            ("如何使用烤箱的滑动搁架？", "半拉出", "oven_15"),
            ("如何为混合即时相机装入相纸盒？", "黑色相纸保护盖", "Manual29_27"),
            ("如何使用混合即时相机拍摄照片？", "半按快门对焦", "Manual29_36"),
        ]

        for question, expected_text, expected_picture in cases:
            with self.subTest(question=question):
                answer = agent.answer(question).text
                self.assertIn(expected_text, answer)
                self.assertIn(expected_picture, answer)


if __name__ == "__main__":
    unittest.main()

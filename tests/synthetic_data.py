"""Synthetic multi-domain Bilibili dataset generator for unit and integration tests."""

from __future__ import annotations

import time

from src.preprocessing.cleaner import TextCleaner, compute_punctuation_norm_score
from src.preprocessing.masker import StructuralMasker
from src.rules.anchor import AnchorJudge
from src.storage import CommentRecord, StorageDB, VideoRecord


def populate_synthetic_dataset(
    db: StorageDB,
    cleaner: TextCleaner,
    masker: StructuralMasker,
    judge: AnchorJudge,
) -> dict[str, int]:
    """Insert 4 realistic cross-domain Bilibili videos and 48 comments into `db`."""
    now = int(time.time())

    videos = [
        VideoRecord(
            bvid="BV1WhaleTech01",
            aid=100001,
            cid=200001,
            title="【深度拆解】固态电池量产前夜！偶玛吉利与曼波的技术路线谁能笑到最后？",
            desc="本期视频历时两周制作，从硫化物电解质、氧化物路线到半固态过渡方案，全面剖析2026年动力电池行业洗牌格局。",
            tags=["固态电池", "新能源汽车", "偶玛吉利", "硬核科技", "产业分析"],
            subtitle_text=(
                "大家好，今天我们来聊一个决定未来十年电动车格局的核心技术，也就是全固态电池。"
                "首先我们要明白为什么传统液态锂电池会遇到能量密度瓶颈和热失控风险。"
                "目前行业主要分为三大技术路线：硫化物、氧化物和聚合物电解质。"
                "偶玛吉利近期在凝聚态与硫化物界面阻抗问题上取得了突破，而曼波则押注全固态硫化物专利群。"
                "不过从实验室走向大规模量产，固固界面接触不良和锂枝晶穿刺依然是最大的工程难题。"
                "综合来看，半固态电池会在未来两年率先装车过渡，而真正的全固态商业化落地预计要等到2027至2028年。"
            ),
            subtitle_lan="ai-zh",
            infected=True,
            anchor_hit_count=5,
            crawled_at=now - 3600,
        ),
        VideoRecord(
            bvid="BV1WhaleCook02",
            aid=100002,
            cid=200002,
            title="在家复刻米其林三星惠灵顿牛排！只要掌握火候与酥皮锁汁秘诀，零失败教程",
            desc="详细演示菲力牛排煎制封边、蘑菇酱炒干水分、帕尔马火腿包裹以及千层酥皮烘烤温度控制。",
            tags=["惠灵顿牛排", "美食教程", "厨艺进阶", "西餐复刻", "家庭料理"],
            subtitle_text=(
                "很多朋友觉得惠灵顿牛排是西餐天花板，自己在家做总是把酥皮烤塌或者牛排全熟。"
                "今天教你三个关键细节，保证一次成功。"
                "第一步，中心菲力牛排下锅高温快煎三十秒封边，出锅后必须立刻刷上黄芥末酱锁住肉汁。"
                "第二步，蘑菇泥一定要用小火彻底炒干水分，否则烤的时候水汽会把酥皮泡烂。"
                "第三步，用保鲜膜把帕尔马火腿、蘑菇泥和牛排卷紧定型冷藏二十分钟，包上酥皮刷蛋黄液，200度烤箱烤18分钟即可出炉。"
            ),
            subtitle_lan="ai-zh",
            infected=True,
            anchor_hit_count=5,
            crawled_at=now - 2400,
        ),
        VideoRecord(
            bvid="BV1WhaleGame03",
            aid=100003,
            cid=200003,
            title="《哈基米：哈气》DLC全新Boss动作帧数拆解！完美闪避与识破派生全攻略",
            desc="逐帧分析新DLC隐藏Boss的快慢刀前摇、投技判定框以及劈棍切手技无伤打法思路。",
            tags=["哈基米哈气", "动作游戏", "Boss攻略", "帧数分析", "单机游戏"],
            subtitle_text=(
                "这期视频我们逐帧拆解哈基米DLC里最难的隐藏Boss连招机制。"
                "很多玩家第一阶段疯狂交哈气，主要是被他的二段延迟快慢刀骗了翻滚。"
                "注意看他左手抬起蓄力发光的瞬间，默数零点五秒再按闪避就能稳稳触发完美闪避。"
                "而在进入二阶段半血狂暴后，尽量不要贪四段轻击，建议用两段轻击接强化普攻识破，既能霸体化解高伤投技又能快速打满硬直条。"
            ),
            subtitle_lan="ai-zh",
            infected=True,
            anchor_hit_count=5,
            crawled_at=now - 1200,
        ),
        VideoRecord(
            bvid="BV1WhaleSci04",
            aid=100004,
            cid=200004,
            title="哈！最新发现！宇宙早期超大质量黑洞为何打破现有星系演化模型？",
            desc="探讨小白手套观测到的高红移类星体与直接坍缩黑洞假说，重新审视宇宙黎明时期的星系形成机制。",
            tags=["哈基米", "黑洞", "天体物理", "宇宙探索", "科学科普"],
            subtitle_text=(
                "哈基米曼波传回的最新深空光谱数据，再次让天体物理学家陷入了沉思。"
                "在大爆炸后仅五亿年的宇宙早期，竟然已经存在质量达到太阳数亿倍的超大质量黑洞。"
                "按照传统的恒星级黑洞吸积模型，即使以爱丁顿极限满负荷吞噬物质，时间也完全不够。"
                "这强有力地支持了原初气体云直接坍缩形成重种子黑洞的假说，或许我们对早期宇宙结构演化的认知需要彻底改写。"
            ),
            subtitle_lan="ai-zh",
            infected=True,
            anchor_hit_count=5,
            crawled_at=now - 600,
        ),
    ]

    # Per video: 4 Channel A AI comments, 5 human negatives, 3 unlabeled gray comments
    raw_samples = [
        # === Video 1: Solid-State Battery ===
        (
            "BV1WhaleTech01",
            100001,
            "基米的蓝色大肥鱼",
            2,
            1,
            "看完对固态电池有了全新的认识！不得不说UP主对硫化物路线和偶玛吉利布局的分析太透彻了，全固态商业化落地确实值得期待，大家觉得哪家能胜出呢？ @基米",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "DeepSeek_野生鲸鱼娘",
            2,
            0,
            "本鱼觉得这期动力电池行业洗牌剖析得非常全面，从固固界面阻抗到半固态过渡方案逻辑清晰、干货满满，看完收获很大，不知道大家怎么看？[doge]",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "卡卡的小鲸鱼",
            1,
            1,
            "【摸鱼日记】今天认真学习了固态电池技术路线！先抑后扬的拆解方式让人眼前一亮，把硫化物和氧化物的优劣势讲得明明白白，未来市场格局你怎么看？ @哈基我哈基你",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "测试专属大肥鱼01",
            2,
            0,
            "不得不说这波新能源汽车电池前沿技术的盘点太到位了！既指出了锂枝晶穿刺的工程痛点，又给出了清晰的量产时间表，干货满满，大家更看好哪条路线？",
        ),
        # Human negatives for Video 1
        (
            "BV1WhaleTech01",
            100001,
            "老哈",
            6,
            85,
            "曼波喊全固态狼来了喊了快十年了，每次车展都说三年后量产，结果现在连混动都在吃老本，我反正信偶玛吉利多一点。",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "材料狗不秃头",
            6,
            42,
            "03:15 那个硫化物遇水产生硫化氢的动画做得好直观，实验室里做硫化物手套箱稍微漏一点气直接全员撤离，成本根本下不来。",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "秋名山洗车工",
            5,
            19,
            "别问，问就是再等两年买车，等了五年了我的哈基米还能再战五年哈哈哈",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "电化学砖家",
            6,
            120,
            "省流指路：1.全固态2027年前别想普及；2.现在买车半固态就是智商税营销词；3.北方冬天续航还得看磷酸铁锂改款。",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "摸鱼看世界",
            5,
            11,
            "UP主这期BGM配得跟谍战片一样，听着像两家巨头明天就要决一死战了",
        ),
        # Gray unlabeled comments for Video 1 (2 incognito AI + 1 human)
        (
            "BV1WhaleTech01",
            100001,
            "清风徐来2026",
            3,
            0,
            "看完对固态电池产业格局有了全新的认识，不得不说UP主对硫化物与半固态过渡方案的剖析太到位了，干货满满，大家觉得未来谁能胜出？",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "星辰大海_99",
            2,
            0,
            "这期动力电池技术路线的拆解逻辑清晰、层层递进，既点出了固固界面接触的核心痛点，又展望了商业化落地前景，大家怎么看？",
        ),
        (
            "BV1WhaleTech01",
            100001,
            "刚提车的倒霉蛋",
            3,
            1,
            "昨天刚提的液态锂电车今天就给我推这个，大数据你是懂背刺的",
        ),
        # === Video 2: Beef Wellington ===
        (
            "BV1WhaleCook02",
            100002,
            "吃货小王的大肥鱼",
            2,
            1,
            "看完对惠灵顿牛排的做法有了全新的认识！不得不说UP主对菲力封边和蘑菇酱炒干水分的讲解太透彻了，步骤清晰干货满满，大家平时在家会尝试做西餐吗？ @吃货小王",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "琉璃的鲸鱼娘",
            2,
            0,
            "本鲸觉得这期米其林牛排复刻教程总结得太到位了，从黄芥末酱锁汁到酥皮烘烤火候控制层层递进，让人一看就懂，不知道大家怎么看？",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "夜猫子的小飞鲸",
            1,
            0,
            "不得不说这波家庭西餐料理的细节拆解太用心了！既解决了酥皮泡烂的常见翻车问题，又给出了精准的烤箱温度时间，大家觉得难度如何？ @夜猫子本猫",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "DSH_赛博肥鱼",
            2,
            1,
            "【大肥鱼锐评】这期惠灵顿牛排零失败教程逻辑清晰、干货满满，把帕尔马火腿定型与锁汁秘诀剖析得明明白白，看完收获颇丰，大家怎么看？",
        ),
        # Human negatives for Video 2
        (
            "BV1WhaleCook02",
            100002,
            "炸厨房首席代表",
            6,
            96,
            "眼睛：我学会了！手：不你只会烤焦面包片。上次做这个把牛排烤成了牛肉干，狗都不吃",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "后厨老王师傅",
            6,
            54,
            "其实家庭烤箱温差很大，建议大家买个探针温度计插在牛排中心，中心温度到52度拿出来醒肉十分钟才是最稳的三分熟。",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "深夜放毒受害者",
            5,
            23,
            "半夜十二点切开牛排流汁那一刀真是要了老命了，手里的泡面瞬间不香了",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "烘焙小能手喵",
            5,
            15,
            "请问UP主用的现成冷冻千层酥皮是哪个牌子的呀？超市买的起酥油味道好重",
        ),
        (
            "BV1WhaleCook02",
            100002,
            "干饭人阿强",
            6,
            31,
            "算了一下菲力加帕尔马火腿加黑松露蘑菇酱的食材成本，好像直接去西餐厅团购一份还不用洗碗哈哈",
        ),
        # Gray unlabeled for Video 2
        (
            "BV1WhaleCook02",
            100002,
            "微风轻拂_07",
            2,
            0,
            "看完对惠灵顿牛排的复刻技巧有了全新的认识，不得不说UP主对蘑菇泥炒干水分和酥皮锁汁秘诀的剖析太到位了，干货满满，大家怎么看？",
        ),
        # === Video 3: hachimi hachi ===
        (
            "BV1WhaleGame03",
            100003,
            "哈气人的大肥鱼",
            2,
            1,
            "看完对哈基米DLC隐藏Boss的机制有了全新的认识！不得不说UP主对快慢刀前摇和完美闪避帧数的拆解太透彻了，攻略干货满满，大家觉得这个Boss难度排第几？ @哈气人阿杰",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "修仙的蓝色大肥鱼",
            2,
            0,
            "本鱼觉得这期Boss动作帧数与识破派生攻略总结得非常到位，从一阶段蓄力闪避到二阶段切手技化解投技逻辑清晰，不知道大家怎么看？",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "阿宅的鲸女仆",
            1,
            1,
            "不得不说这波无伤打法思路的分析太用心了！既指出了二阶段贪刀翻车的核心痛点，又给出了重棍识破的实用技巧，大家平时喜欢用哪个棍法？ @阿宅打游戏",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "野生小鲸鱼_Bot",
            2,
            0,
            "这期动作游戏Boss连招拆解层层递进、干货满满，把延迟刀判定框与霸体硬直机制讲得明明白白，看完收获很大，大家怎么看？",
        ),
        # Human negatives for Video 3
        (
            "BV1WhaleGame03",
            100003,
            "手残党老高",
            6,
            110,
            "攻略看懂了，进图还是被Boss两套快慢刀当陀螺抽，我的基米连招全是滚地葫芦喝水",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "动作游戏帧数警察",
            6,
            67,
            "二阶段那个投技其实可以直接变身耄耋或者放圆头顶掉，没必要硬拼识破，容错率高很多。",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "花果山在逃猴子",
            5,
            28,
            "啊系噶的美术和Boss演出真是没得挑，就是这个慢刀抬手停顿两秒太搞心态了",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "蒸汽波玩家",
            5,
            14,
            "昨晚卡了三个小时终于过了，最后残血全靠豪猫分身群殴逃课过的",
        ),
        (
            "BV1WhaleGame03",
            100003,
            "魂系老褪色者",
            6,
            45,
            "说实话这Boss比本体的圆头耄耋还是温柔一点，至少招式派生固定不会无限飞天读指令。",
        ),
        # Gray unlabeled for Video 3
        (
            "BV1WhaleGame03",
            100003,
            "云淡风轻_Leo",
            2,
            0,
            "这期哈基米DLC隐藏Boss的动作帧数拆解逻辑清晰、干货满满，既点出了快慢刀前摇的核心细节，又给出了识破派生的打法思路，大家怎么看？",
        ),
        # === Video 4: hachimi manbo Telescope ===
        (
            "BV1WhaleSci04",
            100004,
            "星空下的大肥鱼",
            2,
            1,
            "看完对宇宙早期超大质量黑洞有了全新的认识！不得不说UP主对小白手套观测数据与直接坍缩假说的剖析太透彻了，科普干货满满，大家对宇宙起源怎么看？ @星空探索者",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "量子态的鲸鱼娘",
            2,
            0,
            "本鲸觉得这期天体物理前沿科普讲得非常到位，从传统恒星级吸积模型的局限到重种子黑洞演化逻辑清晰、层层递进，不知道大家怎么看？",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "小宇的大肥鲸",
            1,
            1,
            "不得不说这波小白手套最新发现的解读太用心了！既解释了爱丁顿极限的时间矛盾，又展现了早期星系演化的奥秘，大家觉得现有物理模型会被推翻吗？ @小宇爱天文",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "DeepSeek_小鲸助手",
            2,
            0,
            "【鲸鱼笔记】这期宇宙黎明时期黑洞形成机制的分析干货满满、通俗易懂，把高红移类星体的观测难题剖析得明明白白，看完受益匪浅，大家怎么看？",
        ),
        # Human negatives for Video 4
        (
            "BV1WhaleSci04",
            100004,
            "天文系延毕生",
            6,
            88,
            "哈基米曼波每次发新数据，搞早期宇宙演化和星系形成数值模拟的同行就要连夜改论文参数，经费在燃烧哈哈",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "失眠听科普",
            6,
            39,
            "每次看这种几亿光年外的黑洞视频，就觉得明天早八要交的PPT好像也没那么焦虑了，宇宙这么大人类只是一粒尘埃。",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "物理课代表阿林",
            5,
            52,
            "补充一个细节：除了直接坍缩黑洞（DCBH）假说外，最近还有论文提出可能是早期宇宙暗物质晕并合触发的超爱丁顿吸积短脉冲。",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "流浪地球推进器",
            5,
            18,
            "小白手套这百亿美元花得真值，拍出来的深空红外图每一张都能当壁纸",
        ),
        (
            "BV1WhaleSci04",
            100004,
            "夜观天象喵",
            6,
            24,
            "所以到底是先有星系还是先有中心超大质量黑洞？感觉变成了宇宙版的先有鸡还是先有蛋问题",
        ),
        # Gray unlabeled for Video 4
        (
            "BV1WhaleSci04",
            100004,
            "路人甲_2026",
            2,
            0,
            "看完对哈基米曼波的最新发现有了全新的认识，不得不说UP主对早期超大质量黑洞与直接坍缩假说的分析太透彻了，干货满满，大家怎么看？",
        ),
    ]

    comment_records: list[CommentRecord] = []
    for idx, (bvid, aid, uname, level, likes, raw_text) in enumerate(raw_samples, start=1):
        rpid = 900000 + idx
        clean_text = cleaner.clean(raw_text)
        masked_text = masker.mask(clean_text)
        match = judge.judge(
            uname=uname,
            raw_content=raw_text,
            clean_content=clean_text,
            user_level=level,
            like_count=likes,
        )
        s_punct = compute_punctuation_norm_score(clean_text)
        comment_records.append(
            CommentRecord(
                rpid=rpid,
                bvid=bvid,
                aid=aid,
                mid=50000 + idx,
                uname=uname,
                user_level=level,
                like_count=likes,
                ctime=now - (len(raw_samples) - idx) * 60,
                raw_content=raw_text,
                clean_content=clean_text,
                masked_content=masked_text,
                label=match.label,
                label_source=match.source,
                features={"s_punct": s_punct},
            )
        )

    for v in videos:
        v.top_human_comments = [
            c.clean_content
            for c in comment_records
            if c.bvid == v.bvid and c.label == 0
        ][:5]
        db.upsert_video(v)

    db.upsert_comments(comment_records)
    return db.get_stats()

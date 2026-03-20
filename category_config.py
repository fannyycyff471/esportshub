# category_config.py

CATEGORY_RULES = [
    {
        "level1": "国际赛事",
        "level2": "Global",
        "keywords": ["Masters", "Champions", "大师赛", "冠军赛", "东京", "上海"]
    },
    {
        "level1": "联赛体系",
        "level2": "CN",
        "keywords": ["VCT CN", "CN联赛", "启点赛", "中国"]
    },
    {
        "level1": "联赛体系",
        "level2": "Pacific",
        "keywords": ["Pacific", "太平洋"]
    },
    {
        "level1": "联赛体系",
        "level2": "Americas",
        "keywords": ["Americas", "美洲"]
    },
    {
        "level1": "联赛体系",
        "level2": "EMEA",
        "keywords": ["EMEA"]
    },
    {
        "level1": "挑战者赛事",
        "level2": "Global",
        "keywords": ["Challengers", "VCL"]
    },
    {
        "level1": "GC赛事",
        "level2": "Global",
        "keywords": ["Game Changers", "GC"]
    },
]


def classify_league(league_name: str):
    """
    根据联赛名称返回分类结果
    返回格式:
    {
        "level1": "...",
        "level2": "..."
    }
    """
    if not league_name:
        return {
            "level1": "其他赛事",
            "level2": "未知"
        }

    name = league_name.lower()

    for rule in CATEGORY_RULES:
        for keyword in rule["keywords"]:
            if keyword.lower() in name:
                return {
                    "level1": rule["level1"],
                    "level2": rule["level2"]
                }

    return {
        "level1": "其他赛事",
        "level2": "未知"
    }
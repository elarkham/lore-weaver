# src/loreweaver/language_helpers/japanese.py
import unicodedata
from typing import Set, Tuple, Optional
from . import LanguageHelper

class JapaneseHelper(LanguageHelper):
    """Japanese-specific language operations."""

    def get_invalid_identifiers(self) -> Set[str]:
        """Japanese words that should never be identifiers."""
        return {
            # Body parts
            '顔', '目', '鼻', '口', '耳', '頭', '手', '足', '脚', '腕',
            '体', '身体', '頬', '尻尾', '胸', '腹', '背中', '首', '肩',
            # Objects/items
            '服', '食べ物', '水', '本', 'ドア', '窓', '椅子', '机', 'コップ', '皿',
            '鞄', '靴', '帽子', '眼鏡', '時計', 'ペン', '鉛筆', '紙',
            # Interjections/responses
            'はい', 'いいえ', 'うん', 'ええ', 'あ', 'あー', 'えー', 'うーん',
            # Pronouns
            '私', '僕', '俺', '彼', '彼女', '我々', '私たち', 'あなた', '君',
            'お前', '貴様', 'あいつ', 'こいつ', 'そいつ',
            # Common nouns
            '人', '人間', '動物', '友達', '敵', '味方'
        }

    def get_generic_titles(self) -> Set[str]:
        """Japanese titles that should be ROLE, not PROPER_NAME."""
        return {
            # Royal/noble titles
            '王', '女王', '王子', '姫', '皇帝', '皇后', '殿下', '陛下',
            '公', '侯', '伯', '子', '男',  # ← ADD: Five ranks of nobility
            '公爵', '侯爵', '伯爵', '子爵', '男爵',  # ← ADD: Full noble titles
            '嬢', 'お嬢', 'お嬢様', '嬢様',  # ← ADD: Young lady/miss variants
            '卿', '閣下', '猊下',  # ← ADD: Other honorific titles

            # Professional titles
            '部長', '課長', '社長', '会長', '係長', '主任',
            '先生', '教授', '博士', '医者', '看護師',

            # Military titles
            '大将', '中将', '少将', '大佐', '中佐', '少佐',
            '大尉', '中尉', '少尉', '軍曹', '兵士',

            # Honorifics/relationships
            'さん', '様', '君', 'ちゃん', '殿',
            'お父さん', 'お母さん', 'お兄さん', 'お姉さん',
            '先輩', '後輩', '同僚', '友人'
        }

    def get_organization_suffixes(self) -> Set[str]:
        """Japanese organization terms that shouldn't be proper names alone."""
        return {
            'ギルド', '団', '会', '組', '隊', '軍団', 'パーティー',
            'チーム', 'グループ', '組織', '連合', '同盟', '連盟',
            '社', '商会', '協会', '組合', 'クラン'
        }

    def get_compound_suffixes(self) -> Set[str]:
        """Japanese compound suffixes that indicate variants of a base name."""
        return {
            # Noble houses
            '侯爵家', '伯爵家', '公爵家', '子爵家', '男爵家',
            # Territories
            '侯爵領', '伯爵領', '公爵領', '子爵領', '男爵領',
            # Family/clan variants
            '家', '氏', '一族', '領'
        }

    def extract_base_and_suffix(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract base name and suffix from compound terms."""
        all_suffixes = (
            self.get_compound_suffixes() |
            self.get_organization_suffixes()
        )

        for suffix in sorted(all_suffixes, key=len, reverse=True):
            if text.endswith(suffix) and len(text) > len(suffix):
                return (text[:-len(suffix)], suffix)

        return (None, None)

    def get_location_indicators(self) -> Set[str]:
        """Japanese words indicating locations."""
        return {
            # Stores/shops
            '店', '店舗', '屋', '商店', 'ショップ', 'ストア',
            'マート', 'デパート', '百貨店', 'コンビニ',
            # Food/drink
            'レストラン', 'カフェ', 'バー', '居酒屋', '食堂',
            '喫茶店', 'ビストロ', 'ベーカリー', 'パン屋',
            # Lodging
            'ホテル', '旅館', '宿', 'モーテル', 'ホステル',
            '民宿', 'ペンション',
            # Workshops/offices
            '鍛冶屋', '工房', '作業場', '事務所', 'オフィス',
            'スタジオ', '研究所', 'ラボ', '工場',
            # Public buildings
            '病院', 'クリニック', '学校', '大学', '図書館',
            '銀行', '博物館', '美術館', '劇場', '映画館',
            # Public spaces
            '公園', '広場', '通り', '道', '街', '駅',
            'ターミナル', 'プラザ', 'センター'
        }

    def is_name_subset(self, name1: str, name2: str) -> bool:
        """
        Checks if two Japanese names might be the same entity.
        Now simpler - just checks for exact matches or clear relationships.
        """
        # Normalize for comparison
        n1 = self.normalize_name(name1)
        n2 = self.normalize_name(name2)

        # Direct equality check
        if n1 == n2:
            return True

        # For organizations, check if one contains the other with org suffixes
        org_suffixes = self.get_organization_suffixes()
        n1_has_org = any(suffix in name1 for suffix in org_suffixes)
        n2_has_org = any(suffix in name2 for suffix in org_suffixes)

        if n1_has_org and n2_has_org:
            # Extract the non-suffix parts
            n1_prefix = name1
            n2_prefix = name2
            for suffix in org_suffixes:
                n1_prefix = n1_prefix.replace(suffix, '').strip()
                n2_prefix = n2_prefix.replace(suffix, '').strip()

            # Only match if prefixes are substantially the same
            if n1_prefix and n2_prefix:
                n1_norm = self.normalize_name(n1_prefix)
                n2_norm = self.normalize_name(n2_prefix)
                if n1_norm == n2_norm:
                    return True
                # Allow subset only for longer names
                if len(n1_norm) > 2 and len(n2_norm) > 2:
                    if n1_norm in n2_norm or n2_norm in n1_norm:
                        return True

        # For character names, trust Scout's decomposition
        # Don't try to be clever about family/given name relationships
        return False

    def normalize_name(self, name: str) -> str:
        """
        Light normalization for Japanese names.
        Only does unicode normalization and space removal.
        NO honorific stripping since Scout handles that now.
        """
        # Apply unicode normalization
        normalized = unicodedata.normalize('NFC', name)

        # Remove spaces only
        return normalized.replace(" ", "").replace("　", "").strip()

    def extract_family_and_given_names(self, full_name: str) -> Tuple[Optional[str], str]:
        """
        DEPRECATED - Scout handles this now.
        Just returns (None, full_name) to avoid breaking existing code.

        We no longer try to extract family names because:
        1. Scout does this better with full context
        2. Too many false positives
        3. Can't reliably detect all family names
        """
        return (None, self.normalize_name(full_name))

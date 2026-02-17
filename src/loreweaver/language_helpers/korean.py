# src/loreweaver/language_helpers/korean.py
import unicodedata
from typing import Set, Tuple, Optional
from . import LanguageHelper

class KoreanHelper(LanguageHelper):
    """Korean-specific language operations."""

    def __init__(self):
        # We can keep this for reference, but won't use it for extraction anymore
        # Might still be useful for validation in the future
        self.family_names = {
            '김', '이', '박', '최', '정', '강', '조', '윤', '장', '임',
            '한', '오', '서', '신', '권', '황', '안', '송', '류', '전',
            '홍', '고', '문', '양', '손', '배', '백', '허', '유', '남',
            '구', '민', '진', '원', '노', '하', '전', '곽', '성', '차',
            '주', '우', '구', '신', '임', '라', '전', '심', '유', '민'
        }

    def get_invalid_identifiers(self) -> Set[str]:
        """Korean words that should never be identifiers."""
        return {
            # Body parts
            '얼굴', '눈', '코', '입', '귀', '머리', '손', '발', '다리', '팔',
            '몸', '육체', '뺨', '꼬리', '가슴', '배', '등', '목', '어깨',
            # Objects/items
            '옷', '음식', '물', '책', '문', '창문', '의자', '책상', '컵', '접시',
            '가방', '신발', '모자', '안경', '시계', '펜', '연필', '종이',
            # Actions/verbs (past tense forms)
            '먹었어', '갔어', '왔어', '했어', '봤어', '들었어', '말했어', '앉았어',
            # Interjections/responses
            '네', '아', '어', '응', '아니', '예', '음', '흠', '오',
            # Pronouns - expanded
            '나', '너', '그', '그녀', '우리', '너희', '그들', '저', '당신',
            '저희',  # "we/us" formal
            # Common nouns often mistaken for names
            '사람', '인간', '동물', '친구', '적', '아군'
        }

    def get_generic_titles(self) -> Set[str]:
        """Korean titles that should be ROLE, not PROPER_NAME."""
        return {
            '왕', '여왕', '왕자', '공주', '황제', '황후',
            '대장', '부장', '사장', '회장', '과장', '팀장',
            '선생', '선생님', '교수', '박사', '의사', '간호사',
            '기사', '병사', '장군', '대위', '중위', '소위',
            '아저씨', '아줌마', '할아버지', '할머니', '형', '누나', '언니', '오빠',
            '선배', '후배', '동료', '친구', '동생'
        }

    def get_organization_suffixes(self) -> Set[str]:
        """Korean organization terms that shouldn't be proper names alone."""
        return {
            '길드', '클랜', '파티', '팀', '그룹', '단', '회',
            '조직', '연합', '동맹', '연맹', '군단', '부대',
            '상회', '조합', '협회', '사'
        }

    def get_compound_suffixes(self) -> Set[str]:
        """Korean compound suffixes that indicate variants of a base name."""
        return {
            '가문', '가', '씨', '영지', '령', '백작가', '자작가', '후작가'
        }

    def get_location_indicators(self) -> Set[str]:
        """Korean words indicating locations."""
        return {
            # Stores/shops
            '편의점', '상점', '가게', '마트', '백화점', '슈퍼',
            '시장', '매장', '샵', '스토어',
            # Food/drink
            '식당', '카페', '술집', '바', '클럽', '음식점',
            '빵집', '베이커리', '찻집', '주점', '포차',
            # Lodging
            '호텔', '여관', '숙소', '모텔', '민박', '펜션',
            '게스트하우스',
            # Workshops/offices
            '대장간', '공방', '작업실', '사무실', '연구소',
            '스튜디오', '공장', '작업장',
            # Public buildings
            '병원', '학교', '도서관', '은행', '박물관',
            '미술관', '극장', '영화관', '대학', '대학교',
            # Public spaces
            '공원', '광장', '거리', '길', '역', '터미널',
            '센터', '플라자', '로', '동', '구'
        }

    def is_name_subset(self, name1: str, name2: str) -> bool:
        """
        Checks if two Korean names might be the same entity.
        Now much simpler - just checks for exact matches or clear relationships.
        """
        # Normalize for comparison (light normalization only)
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
        # If Scout says they're the same entity, they are
        return False

    def normalize_name(self, name: str) -> str:
        """
        Light normalization for Korean names.
        Only does unicode normalization and space removal.
        NO particle stripping since we can't reliably detect boundaries.
        """
        # Apply unicode normalization (NFC is standard for Korean)
        normalized = unicodedata.normalize('NFC', name)

        # Remove spaces only - Korean names don't have internal spaces
        # But preserve the original if it's meant to have spaces (like org names)
        normalized = normalized.replace(" ", "").strip()

        # That's it! No particle stripping, no complex logic
        # Trust Scout to handle the grammatical parsing
        return normalized

    def extract_family_and_given_names(self, full_name: str) -> Tuple[Optional[str], str]:
        """
        DEPRECATED - Scout handles this now.
        Just returns (None, full_name) to avoid breaking existing code.

        We no longer try to extract family names because:
        1. Scout does this better with full context
        2. Too many false positives with Japanese/Chinese names
        3. Can't reliably detect particle boundaries
        """
        return (None, self.normalize_name(full_name))

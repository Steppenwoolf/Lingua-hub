from app.dictionaries.compound import split_compound, split_compound_sync
from app.dictionaries.personal import (
    delete_dict_entry,
    export_source_tsv,
    import_json_cards,
    is_lexical_candidate,
    list_dict_entries,
    update_dict_entry,
    upsert_personal_entry,
)
from app.dictionaries.store import (
    DICTIONARY_TABLES_SQL,
    delete_dictionary_source,
    get_dictionary_stats,
    has_dictionary_sources,
    init_dictionary_db,
    list_dictionary_sources,
    lookup_word,
    normalize_term,
)

__all__ = [
    "DICTIONARY_TABLES_SQL",
    "delete_dict_entry",
    "delete_dictionary_source",
    "export_source_tsv",
    "get_dictionary_stats",
    "has_dictionary_sources",
    "import_json_cards",
    "init_dictionary_db",
    "is_lexical_candidate",
    "list_dict_entries",
    "list_dictionary_sources",
    "lookup_word",
    "normalize_term",
    "split_compound",
    "split_compound_sync",
    "update_dict_entry",
    "upsert_personal_entry",
]

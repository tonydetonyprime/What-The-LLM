"""How much text a context holds, in words and pages, in the language you work in.

A context is counted in tokens, and a language costs more or fewer tokens per word. The cost
depends on the model's tokenizer, so it is measured with the running model whenever possible;
otherwise the published mean of :data:`SOURCE` is used and said to be so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from .agent_check import Server, _request
from .setups import REPO_URL

SOURCE = "https://arxiv.org/abs/2605.24718"
SOURCE_NOTE = "arXiv 2605.24718 (May 2026), Table 4: mean of 6 tokenizers on the SIB-200 parallel text"
WORDS_PER_PAGE = 400  # An assumption, stated with every page count.

NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "pt": "Portuguese", "it": "Italian", "ro": "Romanian",
    "nl": "Dutch", "de": "German", "da": "Danish", "sv": "Swedish", "ga": "Irish", "pl": "Polish", "cs": "Czech",
    "sl": "Slovenian", "hr": "Croatian", "bg": "Bulgarian", "sk": "Slovak", "et": "Estonian", "hu": "Hungarian",
    "fi": "Finnish", "lt": "Lithuanian", "lv": "Latvian", "uk": "Ukrainian", "el": "Greek", "mt": "Maltese",
    "ru": "Russian",
}
# Tokens per word: (mean, lowest tokenizer, highest tokenizer).
PUBLISHED: dict[str, tuple[float, float, float]] = {
    "en": (1.23, 1.21, 1.25), "es": (1.46, 1.31, 1.61), "fr": (1.52, 1.40, 1.67), "pt": (1.53, 1.38, 1.70),
    "it": (1.67, 1.49, 1.86), "ro": (1.92, 1.64, 2.14), "nl": (1.67, 1.44, 1.89), "de": (1.76, 1.55, 1.98),
    "da": (1.87, 1.72, 2.04), "sv": (1.91, 1.74, 2.11), "ga": (2.28, 1.93, 2.47), "pl": (2.25, 1.88, 2.60),
    "cs": (2.28, 2.03, 2.93), "sl": (2.28, 2.02, 2.57), "hr": (2.31, 2.01, 2.58), "bg": (2.33, 1.86, 2.84),
    "sk": (2.45, 2.13, 2.93), "et": (2.78, 2.40, 3.08), "hu": (2.71, 2.21, 3.14), "fi": (2.99, 2.61, 3.41),
    "lt": (2.86, 2.48, 3.33), "lv": (2.97, 2.52, 3.42), "uk": (2.66, 2.16, 3.62), "el": (3.09, 2.29, 5.73),
    "mt": (3.10, 2.61, 3.39),
}

# The same short text in each language, to count with a model's own tokenizer.
SAMPLES = {
    "en": "Every morning, the library opens its doors at nine. Students arrive first, looking for a quiet table near the windows, while older visitors head straight to the newspapers. Last year the city added a small room where people can borrow tools, cameras and even sewing machines. The idea was simple: many things are only needed once or twice, so why should everyone buy them? The librarians now explain how to use a drill as often as how to find a novel. Some neighbours were doubtful at first, but the waiting list keeps growing, and a second room will open in spring.",
    "fr": "Chaque matin, la bibliothèque ouvre ses portes à neuf heures. Les étudiants arrivent les premiers, à la recherche d'une table calme près des fenêtres, tandis que les visiteurs plus âgés vont directement vers les journaux. L'an dernier, la ville a ajouté une petite salle où l'on peut emprunter des outils, des appareils photo et même des machines à coudre. L'idée était simple : beaucoup d'objets ne servent qu'une ou deux fois, alors pourquoi chacun devrait-il les acheter ? Les bibliothécaires expliquent désormais comment utiliser une perceuse aussi souvent que comment trouver un roman. Certains voisins doutaient au début, mais la liste d'attente ne cesse de s'allonger, et une deuxième salle ouvrira au printemps.",
    "es": "Cada mañana, la biblioteca abre sus puertas a las nueve. Los estudiantes llegan primero, en busca de una mesa tranquila junto a las ventanas, mientras que los visitantes mayores van directamente a los periódicos. El año pasado, la ciudad añadió una pequeña sala donde se pueden pedir prestadas herramientas, cámaras e incluso máquinas de coser. La idea era sencilla: muchas cosas solo se necesitan una o dos veces, así que ¿por qué debería comprarlas todo el mundo? Ahora los bibliotecarios explican cómo usar un taladro tan a menudo como cómo encontrar una novela. Al principio algunos vecinos dudaban, pero la lista de espera no deja de crecer y en primavera abrirá una segunda sala.",
    "de": "Jeden Morgen öffnet die Bibliothek um neun Uhr ihre Türen. Zuerst kommen die Studierenden, die einen ruhigen Tisch am Fenster suchen, während ältere Besucher direkt zu den Zeitungen gehen. Letztes Jahr hat die Stadt einen kleinen Raum eingerichtet, in dem man Werkzeuge, Kameras und sogar Nähmaschinen ausleihen kann. Die Idee war einfach: Viele Dinge braucht man nur ein- oder zweimal, warum sollte also jeder sie kaufen? Die Bibliothekarinnen erklären jetzt genauso oft, wie man eine Bohrmaschine benutzt, wie man einen Roman findet. Einige Nachbarn waren anfangs skeptisch, aber die Warteliste wird immer länger, und im Frühling öffnet ein zweiter Raum.",
    "it": "Ogni mattina la biblioteca apre le porte alle nove. Gli studenti arrivano per primi, in cerca di un tavolo tranquillo vicino alle finestre, mentre i visitatori più anziani vanno subito ai giornali. L'anno scorso il comune ha aggiunto una piccola sala dove si possono prendere in prestito attrezzi, macchine fotografiche e persino macchine da cucire. L'idea era semplice: molte cose servono solo una o due volte, quindi perché tutti dovrebbero comprarle? Ora i bibliotecari spiegano come usare un trapano tanto spesso quanto come trovare un romanzo. All'inizio alcuni vicini erano dubbiosi, ma la lista d'attesa continua ad allungarsi e in primavera aprirà una seconda sala.",
    "pt": "Todas as manhãs, a biblioteca abre as portas às nove horas. Os estudantes chegam primeiro, à procura de uma mesa sossegada junto às janelas, enquanto os visitantes mais velhos vão diretamente aos jornais. No ano passado, a cidade acrescentou uma pequena sala onde se podem requisitar ferramentas, máquinas fotográficas e até máquinas de costura. A ideia era simples: muitas coisas só são precisas uma ou duas vezes, então porque é que toda a gente as deveria comprar? Agora os bibliotecários explicam como usar um berbequim tantas vezes como explicam onde encontrar um romance. Alguns vizinhos duvidaram no início, mas a lista de espera não para de crescer e na primavera vai abrir uma segunda sala.",
    "nl": "Elke ochtend opent de bibliotheek om negen uur haar deuren. De studenten komen als eersten, op zoek naar een rustige tafel bij het raam, terwijl oudere bezoekers meteen naar de kranten lopen. Vorig jaar heeft de stad een kleine ruimte toegevoegd waar je gereedschap, camera's en zelfs naaimachines kunt lenen. Het idee was eenvoudig: veel dingen heb je maar een of twee keer nodig, dus waarom zou iedereen ze moeten kopen? De bibliothecarissen leggen nu net zo vaak uit hoe je een boormachine gebruikt als hoe je een roman vindt. Sommige buren twijfelden eerst, maar de wachtlijst blijft groeien en in het voorjaar gaat er een tweede ruimte open.",
    "pl": "Każdego ranka biblioteka otwiera drzwi o dziewiątej. Najpierw przychodzą studenci, którzy szukają spokojnego stolika przy oknie, a starsi goście idą prosto do gazet. W zeszłym roku miasto dodało mały pokój, w którym można wypożyczyć narzędzia, aparaty fotograficzne, a nawet maszyny do szycia. Pomysł był prosty: wiele rzeczy potrzebujemy tylko raz lub dwa razy, więc po co każdy miałby je kupować? Teraz bibliotekarki tłumaczą, jak używać wiertarki, równie często jak to, gdzie znaleźć powieść. Niektórzy sąsiedzi mieli na początku wątpliwości, ale lista oczekujących wciąż się wydłuża i wiosną zostanie otwarty drugi pokój.",
    "ru": "Каждое утро библиотека открывает свои двери в девять часов. Первыми приходят студенты, которые ищут тихий стол у окна, а пожилые посетители идут прямо к газетам. В прошлом году город добавил небольшую комнату, где можно взять на время инструменты, фотоаппараты и даже швейные машины. Идея была простой: многие вещи нужны лишь один или два раза, так зачем каждому их покупать? Теперь библиотекари объясняют, как пользоваться дрелью, так же часто, как подсказывают, где найти роман. Некоторые соседи сначала сомневались, но список ожидания растёт, и весной откроется вторая комната.",
}


def words_in(text: str) -> int:
    return len(text.split())


def _prompt_tokens(server: Server, content: str, timeout: float) -> int:
    reply = _request(f"{server.url}/v1/chat/completions", {
        "model": server.model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 1, "stream": False,
    }, timeout)
    return int(reply["usage"]["prompt_tokens"])


def tokens_per_word(server: Server, texts: dict[str, str], timeout: float = 120.0) -> dict[str, float]:
    """``{language: tokens per word}`` counted by the running model; a language it cannot count is left out."""
    out: dict[str, float] = {}
    try:
        base = _prompt_tokens(server, "a", timeout)  # The chat template and one token.
    except (OSError, ValueError, KeyError, TypeError):
        return out
    for language, text in texts.items():
        words = words_in(text)
        try:
            count = _prompt_tokens(server, text, timeout) - base + 1
        except (OSError, ValueError, KeyError, TypeError):
            continue
        # Outside this, the server did not count the whole text (a cache, another kind of usage).
        if words and 0.8 <= count / words <= 8:
            out[language] = round(count / words, 2)
    return out


@dataclass(slots=True)
class Budget:
    language: str
    tokens_per_word: float
    measured: bool
    text_tokens: int  # Left for text after the instructions and the answer.
    words: int
    pages: int
    reply_words: int
    words_per_second: float | None

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


def budget(
    language: str, ratio: float, context: int, *, measured: bool = False,
    system_tokens: int = 1000, reply_tokens: int = 1000, tokens_per_second: float | None = None,
) -> Budget:
    """What fits in ``context`` once the instructions and the answer have their share."""
    left = max(0, context - system_tokens - reply_tokens)
    words = int(left / ratio)
    return Budget(
        language=language, tokens_per_word=ratio, measured=measured, text_tokens=left, words=words,
        pages=words // WORDS_PER_PAGE, reply_words=int(reply_tokens / ratio),
        words_per_second=round(tokens_per_second / ratio, 1) if tokens_per_second else None,
    )


def share_url(model: str, ratios: dict[str, float]) -> str:
    """The prefilled GitHub form; nothing is sent until the person submits it there."""
    report = {"schema": 1, "model": model, "tokens_per_word": ratios}
    query = {"template": "share-words.yml", "title": f"[Words] {model}"[:200], "report": _dumps(report)}
    return f"{REPO_URL}/issues/new?{urlencode(query)}"


def _dumps(value: Any) -> str:
    import json

    return json.dumps(value, indent=1, ensure_ascii=False)


def clean_report(raw: Any) -> dict[str, Any]:
    """A shared count, keeping a model name and plausible ratios for known languages."""
    if not isinstance(raw, dict):
        raise ValueError("The report is not an object.")
    model = str(raw.get("model") or "").strip()[:120]
    ratios = raw.get("tokens_per_word") if isinstance(raw.get("tokens_per_word"), dict) else {}
    known = {k: round(float(v), 2) for k, v in ratios.items()
             if k in NAMES and isinstance(v, (int, float)) and not isinstance(v, bool) and 0.8 <= v <= 8}
    if not model or any(c in model for c in "<>@\n") or "://" in model or not known:
        raise ValueError("A report needs a model name and at least one plausible count.")
    return {"schema": 1, "model": model, "tokens_per_word": known}

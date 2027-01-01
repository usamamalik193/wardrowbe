"""The brand and size read off a garment's labels: believing only what was really read, and never
overruling a person."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from app.models.item import ClothingItem, ItemStatus
from app.services.ai_service import LABEL_PROMPT, AIService, ClothingTags
from app.services.label_reader import LabelText, parse_label
from app.workers import tagging

# conftest replaces this on the class, so that no other test reaches for a model.
READ_LABEL = AIService.read_label


def _read(text, brand=None, size=None) -> tuple[str | None, str | None]:
    label = parse_label(json.dumps({"text": text, "brand": brand, "size": size}))
    return label.brand, label.size


class TestReadingTheAnswer:
    def test_keeps_what_the_label_says(self):
        text = ["J.CREW", "SIZE  W32 L34", "100% COTTON"]
        assert _read(text, "  J.Crew ", "W32  L34") == ("J.Crew", "W32 L34")

    def test_a_brand_may_be_spread_over_several_lines(self):
        assert _read(["Polo", "Ralph Lauren"], "Polo Ralph Lauren") == ("Polo Ralph Lauren", None)

    def test_a_part_of_the_brand_backs_up_the_rest(self):
        # A real answer to five photos of one shirt, two of them labels.
        text = ["SUPPLIER 200011", "Polo", "Size - M", "Chest - 21.5"]
        assert _read(text, "Polo Ralph Lauren", "M") == ("Polo Ralph Lauren", "M")

    def test_a_short_word_in_common_does_not_back_up_a_brand(self):
        assert _read(["MADE OF COTTON", "SIZE M"], "House of M") == (None, None)
        assert _read(["H&M", "L"], "H&M", "L") == ("H&M", "L")

    def test_every_word_of_a_size_must_be_read(self):
        assert _read(["SIZE M", "CHEST 21.5"], size="M / US 10") == (None, None)

    @pytest.mark.parametrize("size", [42, "42"])
    def test_takes_a_size_given_as_a_number(self, size):
        assert _read(["EUR 42 / US 10"], size=size) == (None, "42")

    def test_throws_away_what_is_not_in_the_text(self):
        # Real answers of a small model to a photo of a care label.
        assert _read(["LAVER A LA MAIN", "SUPPLIER 300021809"], "LACOSTE", "M") == (None, None)

    def test_a_size_must_be_a_word_of_its_own(self):
        assert _read(["COTTON", "MADE IN ITALY"], size="M") == (None, None)

    @pytest.mark.parametrize("text", [[], None, "", [None], [{"line": "Nike"}]])
    def test_believes_nothing_without_text(self, text):
        assert _read(text, "Nike", "M") == (None, None)

    @pytest.mark.parametrize(
        "answer", [None, "", "null", "N/A", "unknown", "Not visible", "BRAND", "size", "-", True]
    )
    def test_an_answer_that_names_nothing_is_empty(self, answer):
        text = ["null N/A unknown not visible brand size true"]
        assert _read(text, answer, answer) == (None, None)

    def test_a_sentence_is_dropped_rather_than_cut(self):
        text = "wash this garment by hand in cold water only"
        assert _read([text], "x " * 60, text) == (None, None)

    def test_finds_the_answer_inside_other_text(self):
        answer = 'Here it is:\n```json\n{"text": ["NIKE", "L"], "brand": "Nike", "size": "L"}\n```'
        assert parse_label(answer) == LabelText("Nike", "L")

    @pytest.mark.parametrize("answer", ["", "I cannot read it.", "[]", '{"brand": "Nike"}'])
    def test_an_unreadable_answer_is_empty(self, answer):
        assert parse_label(answer) == LabelText()


class TestAskingTheModel:
    @pytest.mark.asyncio
    async def test_sends_every_photo_in_a_request_of_its_own(self, item_image):
        service = AIService()
        answer = ('{"text": ["NIKE", "M"], "brand": "NIKE", "size": "M"}', None, None)
        with patch.object(service, "_call_with_fallback", AsyncMock(return_value=answer)) as call:
            label = await READ_LABEL(
                service, item_image.read_bytes, extra_images=[item_image.read_bytes]
            )
        assert label == LabelText("NIKE", "M")
        system, user = call.await_args.args[0]
        assert system["content"] == LABEL_PROMPT
        assert len(user["content"]) == 2
        # An endpoint that takes one image per request still gets the main photo.
        assert len(call.await_args.kwargs["single_image_messages"][1]["content"]) == 1

    @pytest.mark.asyncio
    async def test_raises_when_no_endpoint_answers(self, item_image):
        service = AIService()
        failed = (None, RuntimeError("model crashed"), None)
        with (
            patch.object(service, "_call_with_fallback", AsyncMock(return_value=failed)),
            pytest.raises(RuntimeError, match="model crashed"),
        ):
            await READ_LABEL(service, item_image.read_bytes)


@pytest.fixture
def item_image(tmp_path):
    path = tmp_path / "item.jpg"
    Image.new("RGB", (64, 64), "black").save(path)
    return path


@pytest.fixture
def analyse(db_session, item_image, monkeypatch):
    async def _analyse(item, *, replace=False, error=None, **label):
        _analyse.reads = 0

        class StubAI:
            def __init__(self, *args, **kwargs):
                pass

            async def analyze_image(self, *args, **kwargs):
                return ClothingTags(type="shirt", primary_color="blue", confidence=0.9)

            async def read_label(self, *args, **kwargs):
                _analyse.reads += 1
                if error:
                    raise error
                return LabelText(**label)

        monkeypatch.setattr(tagging, "AIService", StubAI)
        monkeypatch.setattr(tagging, "_tagging_call_budget", lambda _svc: 30)
        with (
            patch("app.workers.tagging.get_db_session", return_value=db_session),
            patch.object(db_session, "close", new_callable=AsyncMock),
        ):
            await tagging.tag_item_image({}, str(item.id), str(item_image), replace=replace)
        await db_session.refresh(item)
        return item.brand, (item.tags or {}).get("size")

    return _analyse


@pytest.fixture
def make_item(db_session, test_user):
    async def _make_item(**columns):
        item = ClothingItem(
            user_id=test_user.id,
            type="shirt",
            image_path="test/image.jpg",
            status=ItemStatus.ready,
            **{"tags": {}, **columns},
        )
        db_session.add(item)
        await db_session.commit()
        await db_session.refresh(item)
        return item

    return _make_item


class TestSavingTheAnswer:
    @pytest.mark.asyncio
    async def test_fills_an_empty_brand_and_size(self, make_item, analyse):
        item = await make_item()
        assert await analyse(item, brand="Levi's", size="M") == ("Levi's", "M")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replace", [False, True])
    async def test_never_overwrites_a_value(self, make_item, analyse, replace):
        item = await make_item(brand="Uniqlo", tags={"size": "L"})
        found = await analyse(item, replace=replace, brand="Levi's", size="M")
        assert found == ("Uniqlo", "L")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replace", [False, True])
    async def test_reading_nothing_erases_nothing(self, make_item, analyse, replace):
        item = await make_item(brand="Uniqlo", tags={"size": "L"})
        assert await analyse(item, replace=replace) == ("Uniqlo", "L")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replace", [False, True])
    async def test_a_cleared_value_is_not_put_back(
        self, client, auth_headers, db_session, make_item, analyse, replace
    ):
        item = await make_item(brand="Levls", tags={"size": "M"})
        response = await client.patch(
            f"/api/v1/items/{item.id}",
            json={"brand": None, "tags": {"size": None}},
            headers=auth_headers,
        )
        assert response.status_code == 200
        await db_session.refresh(item)
        assert item.brand is None
        assert set(item.tags["user_edited_keys"]) == {"brand", "size"}

        found = await analyse(item, replace=replace, brand="Levls", size="M")
        assert found == (None, None)

    @pytest.mark.asyncio
    async def test_other_edits_do_not_lock_an_empty_brand_or_size(
        self, client, auth_headers, db_session, make_item, analyse
    ):
        item = await make_item()
        await client.patch(
            f"/api/v1/items/{item.id}",
            json={"name": "Oxford", "brand": None, "tags": {"fit": "slim", "size": None}},
            headers=auth_headers,
        )
        await db_session.refresh(item)
        assert item.tags["user_edited_keys"] == ["fit"]
        assert await analyse(item, brand="Levi's", size="M") == ("Levi's", "M")

    @pytest.mark.asyncio
    async def test_asks_only_while_something_is_missing(self, make_item, analyse):
        await analyse(await make_item(brand="Uniqlo", tags={"size": "L"}))
        assert analyse.reads == 0
        await analyse(await make_item(tags={"user_edited_keys": ["brand", "size"]}))
        assert analyse.reads == 0
        item = await make_item(brand="Uniqlo")
        assert await analyse(item, brand="Levi's", size="M") == ("Uniqlo", "M")
        assert analyse.reads == 1

    @pytest.mark.asyncio
    async def test_a_failure_does_not_cost_the_analysis(self, make_item, analyse):
        item = await make_item()
        assert await analyse(item, error=RuntimeError("model crashed")) == (None, None)
        assert (item.status, item.primary_color) == (ItemStatus.ready, "blue")

    @pytest.mark.asyncio
    async def test_is_skipped_when_the_job_is_almost_out_of_time(
        self, make_item, analyse, monkeypatch
    ):
        monkeypatch.setattr(tagging, "worker_job_timeout_seconds", lambda: 40)
        item = await make_item()
        assert await analyse(item, brand="Levi's", size="M") == (None, None)
        assert (analyse.reads, item.status) == (0, ItemStatus.ready)

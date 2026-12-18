from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..models import ChatMessage, ChatSession, User
from ..security import audit
from ..services import nlq, persist, sandbox
from ..services.llm import LLM, config_for_user
from ..storage import get_dataset, load_dataset
from ..utils import jsonable
from .deps import DB, CurrentUser, Session

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _session(db, user, sid) -> ChatSession:
    s = db.get(ChatSession, sid)
    if not s or s.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    return s


def _msg_out(m: ChatMessage) -> dict:
    return {"id": m.id, "role": m.role, "content": m.content, "payload": m.payload, "created_at": m.created_at}


@router.get("/sessions")
def sessions(dataset_id: int | None = None, db: Session = DB, user: User = CurrentUser):
    q = db.query(ChatSession).filter_by(owner_id=user.id)
    if dataset_id:
        q = q.filter_by(dataset_id=dataset_id)
    return [{"id": s.id, "title": s.title, "dataset_id": s.dataset_id, "created_at": s.created_at}
            for s in q.order_by(ChatSession.id.desc()).all()]


class NewSession(BaseModel):
    dataset_id: int
    title: str | None = None


@router.post("/sessions")
def new_session(body: NewSession, db: Session = DB, user: User = CurrentUser):
    ds = get_dataset(db, user, body.dataset_id)
    s = ChatSession(owner_id=user.id, dataset_id=ds.id, title=body.title or f"Analysis of {ds.name}")
    db.add(s)
    db.commit()
    db.refresh(s)
    return {"id": s.id, "title": s.title, "dataset_id": s.dataset_id, "created_at": s.created_at}


@router.get("/sessions/{sid}")
def get_session(sid: int, db: Session = DB, user: User = CurrentUser):
    s = _session(db, user, sid)
    return {"id": s.id, "title": s.title, "dataset_id": s.dataset_id, "messages": [_msg_out(m) for m in s.messages]}


@router.delete("/sessions/{sid}")
def delete_session(sid: int, db: Session = DB, user: User = CurrentUser):
    s = _session(db, user, sid)
    db.delete(s)
    db.commit()
    return {"deleted": sid}


class Ask(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


@router.post("/sessions/{sid}/messages")
def ask(sid: int, body: Ask, db: Session = DB, user: User = CurrentUser):
    s = _session(db, user, sid)
    if not s.dataset_id:
        raise HTTPException(400, "This conversation has no dataset attached")
    ds, dv, df = load_dataset(db, user, s.dataset_id)
    history = [{"role": m.role, "content": m.content if m.role == "user" else
                (m.content + ("\nCode used:\n" + m.payload.get("code", "") if m.payload.get("code") else ""))}
               for m in s.messages[-8:]]
    memory = next((m.payload.get("memory", {}) for m in reversed(s.messages) if m.role == "assistant"), {})
    user_msg = ChatMessage(session_id=s.id, role="user", content=body.content, payload={})
    db.add(user_msg)
    db.commit()
    llm = LLM(config_for_user(db, user.id))
    r = nlq.answer(body.content, df, ds.name, llm, history, memory or {})
    r["dataset_version"] = dv.version
    msg = ChatMessage(session_id=s.id, role="assistant", content=r["answer"], payload=jsonable(r))
    db.add(msg)
    if len(s.messages) <= 2 and s.title.startswith("Analysis of"):
        s.title = body.content[:80]
    db.commit()
    db.refresh(msg)
    persist.save_analysis(db, user.id, ds.id, dv.version, "chat", body.content[:200],
                          {"session_id": s.id, "message_id": msg.id},
                          {"answer": r["answer"], "code": r.get("code"), "language": r.get("language"),
                           "validation": r.get("validation"), "engine": r.get("engine")})
    audit(db, user, "chat.ask", str(ds.id), language=r.get("language"))
    return {"user": _msg_out(user_msg), "assistant": _msg_out(msg)}


@router.get("/suggestions/{dataset_id}")
def suggestions(dataset_id: int, db: Session = DB, user: User = CurrentUser):
    _, _, df = load_dataset(db, user, dataset_id)
    return nlq.suggested_questions(df)


class ExecIn(BaseModel):
    dataset_id: int
    version: int | None = None
    language: str
    code: str = Field(max_length=20000)


@router.post("/execute")
def execute(body: ExecIn, db: Session = DB, user: User = CurrentUser):
    """Run user-edited Python/SQL in the sandbox (read-only on the dataset)."""
    ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
    try:
        if body.language == "python":
            out = sandbox.run_python(body.code, df)
        elif body.language == "sql":
            out = sandbox.run_sql(body.code, df)
        else:
            raise HTTPException(400, "language must be python or sql")
    except sandbox.SandboxError as e:
        return {"status": {"ok": False, "error": str(e)}}
    audit(db, user, "sandbox.execute", str(ds.id), language=body.language, ok=out["status"]["ok"])
    return jsonable(out)

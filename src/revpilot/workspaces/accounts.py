"""Account lifecycle and role-controlled company settings."""

import secrets
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from revpilot.api.deps import RateLimiter
from revpilot.workspaces.models import (
    DataRow,
    LoginSession,
    Membership,
    User,
    Workspace,
    WorkspaceAudit,
    WorkspaceInvite,
)
from revpilot.workspaces.schemas import (
    BusinessDetails,
    CompanyProfile,
    InviteClaim,
    InviteRequest,
    Login,
    PlanningAssumptions,
    Progress,
    Registration,
)
from revpilot.workspaces.security import (
    Access,
    Credentials,
    CurrentUser,
    Db,
    Manager,
    Owner,
    Tenant,
    check_password,
    hash_password,
    new_session,
    token_hash,
)

router = APIRouter(tags=["company accounts"])
_ip_limit = RateLimiter(window_seconds=300)
_email_limit = RateLimiter(window_seconds=300)


def auth_limit(request: Request, email: str) -> None:
    _ip_limit.check(request.client.host if request.client else "unknown", 90)
    _email_limit.check(email, 10)


def audit(db: Db, access: Access, event: str, target: str | None = None) -> None:
    db.add(
        WorkspaceAudit(
            workspace_id=access.workspace.id, user_id=access.user.id, event=event, target=target
        )
    )


def company_payload(company: Workspace, role: str) -> dict:
    return {
        "id": company.id,
        "name": company.name,
        "currency": company.currency,
        "profile": company.profile,
        "business": company.business,
        "assumptions": company.assumptions,
        "onboarding_step": company.onboarding_step,
        "role": role,
    }


@router.post("/accounts/register", status_code=201)
def register(data: Registration, request: Request, response: Response, db: Db) -> dict:
    auth_limit(request, data.email)
    user = User(id=str(uuid4()), email=data.email, password_hash=hash_password(data.password))
    db.add(user)
    try:
        db.flush()
        token = new_session(db, user.id)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Unable to register with this address.") from exc
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "email": user.email}


@router.post("/accounts/login")
def login(data: Login, request: Request, response: Response, db: Db) -> dict:
    auth_limit(request, data.email)
    user = db.scalar(select(User).where(User.email == data.email))
    verified = check_password(data.password, user.password_hash if user else None)
    if user is None or not verified:
        raise HTTPException(401, "Email or password is incorrect.")
    token = new_session(db, user.id)
    db.commit()
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "email": user.email}


@router.post("/accounts/logout", status_code=204)
def logout(user: CurrentUser, credentials: Credentials, db: Db) -> Response:
    if credentials:
        db.execute(
            delete(LoginSession).where(
                LoginSession.token_hash == token_hash(credentials.credentials),
                LoginSession.user_id == user.id,
            )
        )
        db.commit()
    return Response(status_code=204)


@router.get("/accounts/me")
def account(user: CurrentUser) -> dict:
    return {"id": user.id, "email": user.email}


@router.get("/workspaces")
def list_workspaces(user: CurrentUser, db: Db) -> list[dict]:
    rows = db.execute(
        select(Workspace, Membership.role)
        .join(Membership, Workspace.id == Membership.workspace_id)
        .where(Membership.user_id == user.id)
        .order_by(Workspace.created_at, Workspace.id)
    )
    return [company_payload(company, role) for company, role in rows]


@router.post("/workspaces", status_code=201)
def create_workspace(profile: CompanyProfile, user: CurrentUser, db: Db) -> dict:
    company = Workspace(
        id=str(uuid4()),
        name=profile.name,
        currency=profile.currency,
        profile=profile.model_dump(mode="json", exclude_none=True),
        business={},
        assumptions={},
        onboarding_step=2,
    )
    db.add(company)
    db.flush()
    db.add(Membership(workspace_id=company.id, user_id=user.id, role="owner"))
    audit(db, Access(company, user, "owner"), "workspace.created")
    db.commit()
    return company_payload(company, "owner")


@router.get("/workspaces/{workspace_id}")
def read_workspace(access: Tenant) -> dict:
    return company_payload(access.workspace, access.role)


@router.put("/workspaces/{workspace_id}/profile")
def save_profile(profile: CompanyProfile, access: Manager, db: Db) -> dict:
    company = access.workspace
    db.refresh(company, with_for_update=True)
    financial_details = {"selling_price", "arpa", "monthly_revenue", "marketing_budget", "cac"}
    if profile.currency != company.currency and (
        financial_details.intersection(company.business)
        or "cpl" in company.assumptions
        or db.scalar(select(DataRow.id).where(DataRow.workspace_id == company.id).limit(1))
    ):
        raise HTTPException(409, "Clear financial inputs and imports before changing currency.")
    company.name, company.currency = profile.name, profile.currency
    company.profile = profile.model_dump(mode="json", exclude_none=True)
    audit(db, access, "profile.updated")
    db.commit()
    return company_payload(company, access.role)


@router.put("/workspaces/{workspace_id}/business")
def save_business(details: BusinessDetails, access: Manager, db: Db) -> dict:
    company = access.workspace
    db.refresh(company, with_for_update=True)
    company.business = details.model_dump(exclude_none=True)
    company.onboarding_step = max(3, company.onboarding_step)
    audit(db, access, "business.updated")
    db.commit()
    return company_payload(company, access.role)


@router.put("/workspaces/{workspace_id}/onboarding")
def progress(data: Progress, access: Manager, db: Db) -> dict:
    company = access.workspace
    db.refresh(company, with_for_update=True)
    if data.step > company.onboarding_step + 1:
        raise HTTPException(422, "Complete or skip the current step first.")
    company.onboarding_step = max(company.onboarding_step, data.step)
    audit(db, access, "onboarding.updated")
    db.commit()
    return company_payload(company, access.role)


@router.put("/workspaces/{workspace_id}/assumptions")
def save_assumptions(values: PlanningAssumptions, access: Manager, db: Db) -> dict:
    access.workspace.assumptions = values.model_dump(exclude_none=True)
    audit(db, access, "assumptions.updated")
    db.commit()
    return company_payload(access.workspace, access.role)


@router.get("/workspaces/{workspace_id}/members")
def members(access: Manager, db: Db) -> list[dict]:
    rows = db.execute(
        select(User.id, User.email, Membership.role)
        .join(Membership, Membership.user_id == User.id)
        .where(Membership.workspace_id == access.workspace.id)
        .order_by(User.email)
    )
    return [{"id": user_id, "email": email, "role": role} for user_id, email, role in rows]


@router.post("/workspaces/{workspace_id}/invites", status_code=201)
def invite(data: InviteRequest, access: Manager, response: Response, db: Db) -> dict:
    if data.role == "admin" and access.role != "owner":
        raise HTTPException(403, "Only an owner can invite an admin.")
    token = secrets.token_urlsafe(32)
    expiry = datetime.now(UTC) + timedelta(hours=24)
    db.add(
        WorkspaceInvite(
            token_hash=token_hash(token),
            workspace_id=access.workspace.id,
            role=data.role,
            expires_at=expiry,
        )
    )
    audit(db, access, "invite.created")
    db.commit()
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "expires_at": expiry}


@router.post("/workspace-invites/accept")
def accept_invite(data: InviteClaim, user: CurrentUser, db: Db) -> dict:
    invite = db.execute(
        update(WorkspaceInvite)
        .where(
            WorkspaceInvite.token_hash == token_hash(data.token),
            WorkspaceInvite.expires_at > datetime.now(UTC),
            WorkspaceInvite.accepted_at.is_(None),
        )
        .values(accepted_at=datetime.now(UTC))
        .returning(WorkspaceInvite)
    ).scalar_one_or_none()
    if invite is None:
        raise HTTPException(404, "Invite is invalid, expired, or already used.")
    company = db.get(Workspace, invite.workspace_id)
    if company is None:
        raise HTTPException(404, "Workspace not found.")
    membership = db.get(Membership, (company.id, user.id))
    role = membership.role if membership else invite.role
    if membership is None:
        db.add(Membership(workspace_id=company.id, user_id=user.id, role=role))
        audit(db, Access(company, user, role), "member.joined", user.id)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Membership changed. Sign in again to refresh.") from exc
    return company_payload(company, role)


@router.delete("/workspaces/{workspace_id}/members/{user_id}", status_code=204)
def remove_member(user_id: str, access: Owner, db: Db) -> Response:
    membership = db.get(Membership, (access.workspace.id, user_id))
    if membership is None:
        raise HTTPException(404, "Member not found.")
    if membership.role == "owner":
        raise HTTPException(409, "Owner membership cannot be removed.")
    db.delete(membership)
    audit(db, access, "member.removed", user_id)
    db.commit()
    return Response(status_code=204)

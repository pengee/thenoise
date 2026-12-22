"""The mesh medium's HTTP body and routes."""
from __future__ import annotations

from typing import Callable, ClassVar, Optional, Union

from fastapi import FastAPI

from ..jobs import JobPlan, JobQueue
from ..media_request import MediaRequest
from ..media_routes import install_media_routes
from ..utils.media import verified_mesh
from .spec import MeshSpec


class MeshRequest(MediaRequest, MeshSpec):
    """The mesh spec plus what only the wire carries: base64, and several images are views.

    A coarse mesh is media too, but not a picture, so it decodes as raw bytes rather than
    through the picture path; a cascade model reads it off the resolved spec.
    """

    SPEC: ClassVar[type] = MeshSpec
    MEDIA_FIELDS: ClassVar[tuple[str, ...]] = ("image",)
    #: Carried base64 like the media fields, but decoded by hand into the spec's bytes.
    WIRE_ONLY: ClassVar[tuple[str, ...]] = ("coarse_mesh",)

    image: Optional[Union[str, list[str]]] = None
    coarse_mesh: Optional[str] = None

    def to_spec(self):
        spec = super().to_spec()
        if self.coarse_mesh is not None:
            spec = spec.model_copy(update={"coarse_mesh": verified_mesh("coarse_mesh", self.coarse_mesh)})
        return spec


def install_mesh_routes(app: FastAPI, queue: JobQueue,
                        planner: Callable[[MeshSpec], JobPlan]) -> None:
    install_media_routes(app, queue, planner, "mesh", MeshRequest)


__all__ = ["MeshRequest", "install_mesh_routes"]

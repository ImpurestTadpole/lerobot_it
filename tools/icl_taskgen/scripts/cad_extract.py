"""Read a STEP assembly with OpenCascade: every part's mesh in the assembly frame, and the
cylinders of chosen parts (a camera's lens).

    uv run python scripts/cad_extract.py ASSEMBLY.STEP OUT.npz [--cylinders PART ...]

Saves per part: triangles (n, 3, 3) in mm, assembly frame; prints each part's bounding box and,
for the --cylinders parts, every cylindrical face: radius, axis direction, a point on the axis,
and the face's extent along the axis.
"""

import sys
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_ChildIterator, TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool


def name_of(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return "?"


def triangles(shape) -> np.ndarray:
    BRepMesh_IncrementalMesh(shape, 0.1, False, 0.3, True)
    out = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            pts = []
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                pts.append((p.X(), p.Y(), p.Z()))
            pts = np.asarray(pts)
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                out.append(pts[[a - 1, b - 1, c - 1]])
        exp.Next()
    return np.asarray(out).reshape(-1, 3, 3)


def cylinders(shape):
    rows = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        s = BRepAdaptor_Surface(face, True)
        if s.GetType() == GeomAbs_Cylinder:
            cyl = s.Cylinder()
            ax = cyl.Axis()
            d, p = ax.Direction(), ax.Location()
            direction = np.array([d.X(), d.Y(), d.Z()])
            point = np.array([p.X(), p.Y(), p.Z()])
            vmin, vmax = s.FirstVParameter(), s.LastVParameter()
            rows.append((cyl.Radius(), direction, point + direction * (vmin + vmax) / 2, vmax - vmin))
        exp.Next()
    return rows


def main() -> None:
    step, out = Path(sys.argv[1]), Path(sys.argv[2])
    want_cyl = sys.argv[sys.argv.index("--cylinders") + 1:] if "--cylinders" in sys.argv else []
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step)) != IFSelect_RetDone:
        sys.exit(f"cannot read {step}")
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    parts = {}

    def children(label: TDF_Label):
        it = TDF_ChildIterator(label, False)
        while it.More():
            yield it.Value()
            it.Next()

    def walk(label: TDF_Label, loc: TopLoc_Location, path: str):
        if tool.IsAssembly_s(label):
            for c in children(label):
                if not tool.IsComponent_s(c):
                    continue
                ref = TDF_Label()
                tool.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(tool.GetLocation_s(c)), f"{path}/{name_of(ref)}")
        elif tool.IsSimpleShape_s(label):
            shape = tool.GetShape_s(label).Moved(loc)
            key = path.strip("/") or name_of(label)
            while key in parts:
                key += "+"
            parts[key] = shape

    # Top-level shapes: children of the shape tool's root that no other shape uses.
    for r in children(tool.Label()):
        if tool.IsTopLevel(r) and tool.IsFree_s(r):
            walk(r, TopLoc_Location(), "" if tool.IsAssembly_s(r) else name_of(r))

    arrays = {}
    for key, shape in parts.items():
        tri = triangles(shape)
        arrays[key] = tri
        flat = tri.reshape(-1, 3)
        lo, hi = flat.min(0), flat.max(0)
        print(f"{key:60s} {len(tri):7d} tris  min {np.round(lo, 1).tolist()}  max {np.round(hi, 1).tolist()}")
        if any(w in key for w in want_cyl):
            for radius, direction, centre, length in sorted(cylinders(shape), key=lambda r: -r[0])[:12]:
                print(f"    cylinder r {radius:6.2f} mm  axis {np.round(direction, 3).tolist()}  "
                      f"centre {np.round(centre, 2).tolist()}  length {length:.2f}")
    np.savez_compressed(out, **{k.replace("/", "|"): v for k, v in arrays.items()})
    print(f"saved {len(arrays)} parts to {out}")


if __name__ == "__main__":
    main()

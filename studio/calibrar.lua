--[[ Pinta una prenda ya importada con colores que dicen de qué sitio de la plantilla es cada punto, para saber dónde cae en un cuerpo.
Las fotos (captura de Studio) las lee ropa/calibra.py: `leer` para el pantalón y `leer_fino` para el tronco.  No sube nada: la malla pintada vive en memoria.

  local C = require(este módulo)
  local pintada = C.pinta(accesorio, "Q", { "X", "Y" }, { X = { -.75, .02 }, Y = { -.15, .68 } })   -- rojo = primer eje, verde = segundo
  C.placa(modelo, x, y, z, .07)   -- carta de 9 x 9 colores junto a la prenda, para corregir el tono de la pantalla

Para el tronco: X en {-.75,.02} {-.02,.75} {-1.15,-.6} {.6,1.15} e Y en {-.15,.68} {.62,1.45}, de frente y de espaldas (16 fotos),
cámara a 55 studs con FieldOfView 3, con el pantalón puesto debajo. ]]
local C = {}

function C.pinta(acc, nombre, ejes, rango)
	local AS = game:GetService("AssetService")
	local h = acc.Handle
	local capa = h:FindFirstChildWhichIsA("WrapLayer")
	local em = AS:CreateEditableMeshAsync(h.MeshContent)
	local off, col = capa.CageOrigin.Position, {}
	local function q(p, e)
		return math.clamp((p[e] - rango[e][1]) / (rango[e][2] - rango[e][1]), 0, 1)
	end
	for _, f in em:GetFaces() do
		local cs = {}
		for i, v in em:GetFaceVertices(f) do
			if not col[v] then
				local p = em:GetPosition(v) - off
				col[v] = em:AddColor(Color3.new(.25 + .35 * q(p, ejes[1]), .25 + .35 * q(p, ejes[2]), .38), 1)
			end
			cs[i] = col[v]
		end
		em:SetFaceColors(f, cs)
	end
	local m = AS:CreateMeshPartAsync(Content.fromObject(em))
	m.Name, m.Size, m.Material, m.Color, m.CanCollide = "Handle", h.Size, Enum.Material.Neon, Color3.new(1, 1, 1), false
	for _, d in h:GetChildren() do
		if d:IsA("WrapLayer") or d:IsA("Attachment") then d:Clone().Parent = m end
	end
	local a = Instance.new("Accessory")
	a.Name, a.AccessoryType = nombre, acc.AccessoryType
	m.Parent = a
	return a
end

function C.placa(padre, x, y, z, k)
	for i = 0, 8 do
		for j = 0, 8 do
			local p = Instance.new("Part")
			p.Name, p.Anchored, p.CanCollide, p.CastShadow, p.Material = "Muestra", true, false, false, Enum.Material.Neon
			p.Size, p.CFrame = Vector3.new(k, k, .05), CFrame.new(x - i * k, y + j * k, z)
			p.Color = Color3.new(.25 + .35 * i / 8, .25 + .35 * j / 8, .38)
			p.Parent = padre
		end
	end
end

return C

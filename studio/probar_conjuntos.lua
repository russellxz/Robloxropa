--[[ Copias de tu avatar R15 en el mapa de prueba, una por conjunto, que van cambiando de animación.
SIN PROBAR TODAVÍA EN STUDIO: se escribió lejos de Studio; revísalo con la primera prenda antes de fiarte.

Antes: en Workspace debe estar tu avatar con el nombre «MiAvatar», y cada prenda importada y convertida en Accessory
(Avatar > Accessory Fitting Tool) con su nombre: FuegoPantalon, FuegoChaqueta, VarsityPantalon...
Uso: pega todo en la barra de comandos (no en Play). Luego pulsa Run (F8) para ver las animaciones.
No toca tu avatar ni las prendas originales y no sube nada: solo trabaja con copias dentro del mapa. ]]
local CONJUNTOS = {
	{ "Fuego", "FuegoPantalon", "FuegoChaqueta" },
	{ "Varsity", "VarsityPantalon", "VarsityChaqueta" },
	{ "Ocaso", "OcasoPantalon", "OcasoChaqueta" },
}
local TIPO = { Pantalon = Enum.AccessoryType.Pants, Chaqueta = Enum.AccessoryType.Jacket }
local origen = workspace:FindFirstChild("MiAvatar", true)
assert(origen and origen:FindFirstChildOfClass("Humanoid"), "No encuentro «MiAvatar» en Workspace")
assert(origen:FindFirstChildOfClass("Humanoid").RigType == Enum.HumanoidRigType.R15, "«MiAvatar» no es R15")

local antes = workspace:FindFirstChild("PruebaConjuntos")
if antes and antes:GetAttribute("Robloxropa") then antes:Destroy() end -- solo la carpeta que creó este mismo script
local carpeta = Instance.new("Folder")
carpeta.Name = "PruebaConjuntos"
carpeta:SetAttribute("Robloxropa", true)
carpeta.Parent = workspace

local function buscar(nombre)
	for _, o in ipairs(game:GetDescendants()) do
		if o.Name == nombre and o:IsA("Accessory") and not o:IsDescendantOf(carpeta) then return o end
	end
end

local ancho = origen:GetExtentsSize().X + 3
for i, c in ipairs(CONJUNTOS) do
	local era = origen.Archivable
	origen.Archivable = true
	local copia = origen:Clone()
	origen.Archivable = era
	copia.Name = c[1]
	for _, o in ipairs(copia:GetChildren()) do -- fuera la ropa que ya llevaba la copia
		local capa = o:IsA("Accessory") and o:FindFirstChildWhichIsA("WrapLayer", true)
		if capa or o:IsA("Shirt") or o:IsA("Pants") or o:IsA("ShirtGraphic") then o:Destroy() end
	end
	copia:PivotTo(origen:GetPivot() * CFrame.new(ancho * i, 0, 0))
	copia.Parent = carpeta
	copia.HumanoidRootPart.Anchored = true
	for orden = 2, 3 do
		local prenda = buscar(c[orden])
		if prenda then
			local p = prenda:Clone()
			p.AccessoryType = TIPO[c[orden]:sub(#c[1] + 1)]
			local capa = p:FindFirstChildWhichIsA("WrapLayer", true)
			if capa then capa.Order = orden - 1 else warn(c[orden] .. ": no trae WrapLayer (jaulas)") end
			copia:FindFirstChildOfClass("Humanoid"):AddAccessory(p)
		else
			warn("Falta el accesorio " .. c[orden])
		end
	end
end

local s = Instance.new("Script")
s.Name = "Animaciones"
s.Source = [==[
-- Animaciones oficiales de Roblox, 4 segundos cada una; el nombre sale encima de cada copia.
local LISTA = {
	{ "Quieto", 507766388 }, { "Caminar", 507777826 }, { "Correr", 507767714 }, { "Saltar", 507765000 },
	{ "Saludar", 507770239 }, { "Bailar", 507771019 }, { "Animar", 507770677 }, { "Sentarse", 2506281703 },
}
for _, m in ipairs(script.Parent:GetChildren()) do
	local h = m:FindFirstChildOfClass("Humanoid")
	if h then
		task.spawn(function()
			local animador = h:FindFirstChildOfClass("Animator") or Instance.new("Animator", h)
			while true do
				for _, a in ipairs(LISTA) do
					h.DisplayName = m.Name .. " · " .. a[1]
					local x = Instance.new("Animation")
					x.AnimationId = "rbxassetid://" .. a[2]
					local pista = animador:LoadAnimation(x)
					pista.Looped = true
					pista.Priority = Enum.AnimationPriority.Action
					pista:Play()
					task.wait(4)
					pista:Stop(.2)
				end
			end
		end)
	end
end
]==]
s.Parent = carpeta
print("Listo: pulsa Run (F8) y mira las tres copias")

--[[ Escena de prueba de los conjuntos: tres copias del avatar de la persona (con la versión R15) y, detrás, un cuerpo bloque y uno delgado
con la versión de tienda. En Play van cambiando de animación y, acercándose a una copia, la persona se pone ese conjunto.

Antes, en workspace.PruebaRopa: el avatar («MiAvatar»), los cuerpos «CuerpoBloque» y «CuerpoDelgado» y una carpeta «Prendas»
con los accesorios ya importados (FuegoPantalon, FuegoChaqueta, FuegoPantalonR15...).
Se ejecuta en modo edición (barra de comandos o MCP). Solo trabaja con copias, no sube nada y no toca el avatar original. ]]
local B = workspace.PruebaRopa
local P = B.Prendas
local NOMBRES = { "Fuego", "Varsity", "Ocaso" }

local antes = workspace:FindFirstChild("ConjuntosSantoVice")
if antes and antes:GetAttribute("Robloxropa") then antes:Destroy() end -- solo la carpeta que creó este mismo guion
local carpeta = Instance.new("Folder")
carpeta.Name = "ConjuntosSantoVice"
carpeta:SetAttribute("Robloxropa", true)

local faltan = {}
-- Se une a mano: en modo edición AddAccessory suelda la prenda a la cabeza.
local function unir(modelo, a)
	local h = a.Handle
	local t = h:FindFirstChildWhichIsA("Attachment")
	for _, p in modelo:GetChildren() do
		local d = p:IsA("BasePart") and p:FindFirstChild(t.Name)
		if d then
			h.CFrame = d.WorldCFrame * t.CFrame:Inverse()
			local w = Instance.new("Weld")
			w.Name = "AccessoryWeld"
			w.Part0, w.Part1, w.C0, w.C1 = h, p, t.CFrame, d.CFrame
			w.Parent = h
		end
	end
	a.Parent = modelo
end
local function vestir(modelo, conjunto, sufijo)
	for orden, pieza in { "Pantalon", "Chaqueta" } do
		local a = P:FindFirstChild(conjunto .. pieza .. sufijo) or P:FindFirstChild(conjunto .. pieza)
		if a then
			a = a:Clone()
			a.Handle.Anchored = false
			a.Handle:FindFirstChildWhichIsA("WrapLayer").Order = 10 + orden -- por encima de los zapatos
			unir(modelo, a)
		else
			table.insert(faltan, conjunto .. pieza)
		end
	end
end

local function copia(base, nombre, x, z)
	local m = base:Clone()
	m.Name = nombre
	m.Parent = carpeta -- primero al mundo: si se le quita la ropa antes, el cuello y el pie se descolocan
	task.wait(.3)
	for _, o in m:GetChildren() do -- fuera la ropa que ya llevaba (los zapatos, el pelo y los adornos se quedan)
		local capa = o:IsA("Accessory") and o:FindFirstChildWhichIsA("WrapLayer", true)
		local zapato = o:IsA("Accessory") and (o.AccessoryType == Enum.AccessoryType.LeftShoe or o.AccessoryType == Enum.AccessoryType.RightShoe)
		if (capa and not zapato) or o:IsA("Clothing") or o:IsA("ShirtGraphic") or o:IsA("LuaSourceContainer") then o:Destroy() end
	end
	for _, p in m:GetDescendants() do
		if p:IsA("BasePart") then p.Anchored = p == m.HumanoidRootPart end
	end
	local suelo = math.huge
	for _, p in m:GetChildren() do
		if p:IsA("BasePart") then suelo = math.min(suelo, p.Position.Y - p.Size.Y / 2) end
	end
	local raiz = m.HumanoidRootPart
	m:PivotTo(m:GetPivot() + Vector3.new(x - raiz.Position.X, .05 - suelo, z - raiz.Position.Z))
	return m
end

carpeta.Parent = workspace
for i, n in NOMBRES do
	local x = (2 - i) * 9
	local m = copia(B.MiAvatar, n, x, -40)
	vestir(m, n, "R15")
	local aviso = Instance.new("ProximityPrompt")
	aviso.ActionText = "Ponerme este conjunto"
	aviso.ObjectText = n
	aviso.RequiresLineOfSight = false
	aviso.MaxActivationDistance = 12
	aviso.Parent = m.HumanoidRootPart
	for k, c in { "CuerpoBloque", "CuerpoDelgado" } do
		vestir(copia(B[c], n .. (k == 1 and "Bloque" or "Delgado"), x + (k == 1 and 2.4 or -2.4), -26), n, "")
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
local prendas = workspace.PruebaRopa.Prendas
for _, a in prendas:GetChildren() do a.Handle.Anchored = true end -- sueltas caen al vacío; en edición no se anclan porque el validador las rechaza
local tocan = {}
for _, m in script.Parent:GetChildren() do
	local h = m:FindFirstChildOfClass("Humanoid")
	if h then
		h.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.Viewer
		local animador = h:FindFirstChildOfClass("Animator") or Instance.new("Animator", h)
		local pistas = {}
		for i, a in LISTA do
			local x = Instance.new("Animation")
			x.AnimationId = "rbxassetid://" .. a[2]
			pistas[i] = animador:LoadAnimation(x)
			pistas[i].Looped = true
			pistas[i].Priority = Enum.AnimationPriority.Action
		end
		table.insert(tocan, { m, h, pistas })
		local aviso = m.HumanoidRootPart:FindFirstChildOfClass("ProximityPrompt")
		if aviso then
			aviso.Triggered:Connect(function(jugador)
				local yo = jugador.Character and jugador.Character:FindFirstChildOfClass("Humanoid")
				if not yo then return end
				for _, o in jugador.Character:GetChildren() do -- se quita la ropa que lleve encima, solo en esta partida
					local capa = o:IsA("Accessory") and o:FindFirstChildWhichIsA("WrapLayer", true)
					if capa and o.AccessoryType ~= Enum.AccessoryType.LeftShoe and o.AccessoryType ~= Enum.AccessoryType.RightShoe or o:IsA("Clothing") then o:Destroy() end
				end
				for orden, pieza in { "Pantalon", "Chaqueta" } do
					local a = prendas:FindFirstChild(m.Name .. pieza .. "R15") or prendas:FindFirstChild(m.Name .. pieza)
					a = a:Clone()
					a.Handle.Anchored = false
					a.Handle:FindFirstChildWhichIsA("WrapLayer").Order = 10 + orden -- por encima de los zapatos
					yo:AddAccessory(a)
				end
			end)
		end
	end
end
local i = 0
while true do
	i = script:GetAttribute("Fijo") or i % #LISTA + 1 -- «Fijo» = 1 a 8 deja una sola animación
	for _, t in tocan do
		t[2].DisplayName = t[1].Name .. " · " .. LISTA[i][1]
		for k, p in t[3] do if k == i then if not p.IsPlaying then p:Play(.2) end elseif p.IsPlaying then p:Stop(.2) end end
	end
	script:SetAttribute("Ahora", LISTA[i][1])
	local fijo = script:GetAttribute("Fijo")
	for _ = 1, 20 do
		task.wait(.2)
		if script:GetAttribute("Fijo") ~= fijo then break end
	end
end
]==]
s.Parent = carpeta
return #faltan > 0 and "Faltan: " .. table.concat(faltan, ", ") or "Listo: dale a Play"

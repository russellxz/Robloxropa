--[[ Mide un avatar R15 para usarlo como maniquí en el programa.
En Studio: deja una copia del avatar en workspace, pon su nombre abajo y ejecuta esto (barra de comandos o MCP).
Solo lee tamaños, articulaciones y puntos de anclaje; no copia mallas ni texturas.
Guarda el texto que devuelve en avatar/medidas.json (esa carpeta no se sube al repositorio). ]]
local modelo = workspace:FindFirstChild("MiAvatar", true)
local raiz = modelo.HumanoidRootPart.CFrame
local function v(p) return { math.round(p.X * 1e4) / 1e4, math.round(p.Y * 1e4) / 1e4, math.round(p.Z * 1e4) / 1e4 } end
local function rel(p) return v(raiz:PointToObjectSpace(p)) end
local sal = { nombre = modelo.Name, partes = {}, puntos = {}, anclajes = {} }
for _, p in modelo:GetChildren() do
	if p:IsA("BasePart") and p ~= modelo.HumanoidRootPart then
		sal.partes[p.Name] = { v(p.Size), rel(p.Position) }
		for _, a in p:GetChildren() do
			if a:IsA("Attachment") then
				local art = a.Name:match("^(.*)RigAttachment$")
				if art then sal.puntos[art] = rel(a.WorldPosition) else sal.anclajes[a.Name] = rel(a.WorldPosition) end
			end
		end
	end
end
sal.piel = "#" .. modelo.Head.Color:ToHex()
local texto = game:GetService("HttpService"):JSONEncode(sal)
print(texto)
return texto
